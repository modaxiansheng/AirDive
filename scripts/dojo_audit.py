"""Audit RoboDojo shard outputs offline, including unfinished preflights.

Cold denotes the first completed policy call per shard. The classification
assumes one uninterrupted process per shard. The runner records no restart IDs.
Model startup is separate from scene reset and policy execution.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from scripts.dojo_shards import uid


MEASUREMENT = sha256(Path(__file__).with_name("motion_eval.py").read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(value):
    check(type(value) in (int, float) and math.isfinite(value) and value >= 0, "Invalid measurement")
    return value


def roster(path):
    data = json.loads(path.read_bytes())
    limits, seeds = data["step_limits"], data["seeds"]
    check(data["suite"] == "robodojo" and len(data["shards"]) == data["shard_count"] > 0
          and limits and all(type(n) is int and n > 0 for n in limits.values())
          and seeds and seeds == sorted(set(seeds)) and all(type(s) is int and s >= 0 for s in seeds),
          "Invalid manifest")
    batches, seen, counts = {}, set(), defaultdict(list)
    for index, item in enumerate(data["shards"]):
        name = f"shard-{index:03d}"
        check(item["index"] == index and item["file"] == name + ".jsonl", "Invalid shard index")
        raw = (path.parent / item["file"]).read_bytes()
        check(sha256(raw).hexdigest() == item["sha256"], f"Checksum mismatch in {name}")
        jobs = [json.loads(line) for line in raw.splitlines()]
        ids = list(map(uid, jobs))
        check(len(jobs) == item["count"] > 0 and ids == item["uids"]
              and len(set(ids)) == len(ids) and seen.isdisjoint(ids), f"Duplicate or incorrect UID in {name}")
        for job in jobs:
            task, seed, episode = job["task"], job["seed"], job["episode"]
            check(set(job) == {"suite", "task", "seed", "episode"} and job["suite"] == "robodojo"
                  and task in limits and type(seed) is int and seed in seeds
                  and type(episode) is int and episode >= 0, f"Invalid job in {name}")
            counts[task, seed].append(episode)
        check(sum(limits[j["task"]] for j in jobs) == item["step_budget"], "Budget mismatch")
        seen.update(ids)
        batches[name] = jobs
    check(len(seen) == data["total"] and
          sha256("\n".join(sorted(seen)).encode()).hexdigest() == data["uid_set_sha256"], "UID set mismatch")
    for task in limits:
        n = len(counts[task, seeds[0]])
        check(n > 0 and (data["per_task"] is None or n <= data["per_task"])
              and all(sorted(counts[task, s]) == list(range(n)) for s in seeds),
              f"Incomplete episode sequence for {task}")
    return data, batches


def validate(record, budget):
    result, steps = record["result"], record["steps"]
    success, score = result["success"], number(result["score"])
    ik, home = result["ik_misses"], result["home_steps"]
    check(result["protocol"] == "robodojo_rgbd" and type(result["layout_id"]) is int
          and result["layout_id"] == record["job"]["episode"]
          and type(success) is bool and score <= 100 and (not success or score == 100),
          "Invalid native outcome")
    check(all(type(x) is int and x >= 0 for x in (steps, ik, home))
          and ik + home <= steps <= record["budget"] == budget, "Invalid action accounting")
    reset, policy, elapsed = map(number, (record["reset_s"], record["seconds"], record["end_to_end_s"]))
    check(math.isclose(reset + policy, elapsed, abs_tol=1e-6), "Episode clock mismatch")
    motion, ms = record["motion"], record["first_motion_ms"]
    check(record["measurement_sha"] == MEASUREMENT and (ms is None) == (motion is None),
          "Unexpected motion measurement")
    if motion is not None:
        check(number(ms) == motion["ms"] <= 1000 * policy + .01 and motion["arm"] in {"left", "right"}
              and type(motion["step"]) is int and 1 <= motion["step"] <= steps - home
              and len(motion["origin"]) == len(motion["xyz"]) == 3
              and number(motion["displacement_m"]) >= .001
              and math.isclose(math.dist(motion["origin"], motion["xyz"]), motion["displacement_m"],
                               abs_tol=1e-8), "Invalid first motion")
    plans = record["plans"]
    check(isinstance(plans, list) and plans and all(isinstance(p, dict) for p in plans), "Missing plans")
    rejected = sum("rejected" in p for p in plans)
    reply = plans[0].get("total_ms")
    return dict(status="success" if success else "failure", score=score, steps=steps,
                ik_misses=ik, home_steps=home, plans=len(plans), rejected=rejected,
                first_motion_ms=ms, first_reply_ms=number(reply) if reply is not None else None,
                policy_s=policy, reset_s=reset, end_to_end_s=elapsed)


def distribution(values):
    xs = sorted(x for x in values if x is not None)

    def percentile(q):
        if xs:
            pos = (len(xs) - 1) * q
            lo = int(pos)
            return round(xs[lo] + (xs[math.ceil(pos)] - xs[lo]) * (pos - lo), 6)

    return dict(n=len(xs), mean=round(sum(xs) / len(xs), 6) if xs else None,
                p50=percentile(.50), p95=percentile(.95))


def summarize(rows):
    valid = [r for r in rows if r["status"] in ("success", "failure")]
    counts = Counter(r["status"] for r in rows)
    timing = {}
    for label in ("cold", "warm", "unknown"):
        subset = [r for r in valid if r["phase"] == label]
        timing[label] = {key: distribution(r[key] for r in subset) for key in
                         ("first_motion_ms", "first_reply_ms", "reset_s", "policy_s", "end_to_end_s")}
    return dict(scheduled=len(rows), valid=len(valid), missing=counts["missing"],
                init_errors=counts["init_error"], runtime_errors=counts["runtime_error"],
                successes=counts["success"], failures=counts["failure"],
                success_pct_valid=round(100 * counts["success"] / len(valid), 4) if valid else None,
                mean_score_valid=round(sum(r["score"] for r in valid) / len(valid), 4) if valid else None,
                zero_steps=sum(r["steps"] == 0 for r in valid),
                no_motion=sum(r["first_motion_ms"] is None for r in valid),
                plans=sum(r["plans"] for r in valid),
                rejected_plans=sum(r["rejected"] for r in valid),
                episodes_with_rejection=sum(r["rejected"] > 0 for r in valid),
                ik_misses=sum(r["ik_misses"] for r in valid),
                episodes_with_ik_misses=sum(r["ik_misses"] > 0 for r in valid), timing=timing)


def audit(manifest, runs):
    runs, manifest = Path(runs), Path(manifest)
    data, batches = roster(manifest)
    for path in runs.glob("shard-*/out"):
        check(path.parent.name in batches, f"Unscheduled shard {path.parent.name}")
    records, shards = [], {}
    for name, jobs in batches.items():
        folder = runs / name / "out"
        allowed = {uid(job) + ".json" for job in jobs} | {"schedule.json", "startup.json"}
        extra = {p.name for p in folder.glob("*.json")} - allowed
        check(not extra, f"Unexpected or misplaced record in {name}: {sorted(extra)}")
        schedule, startup = folder / "schedule.json", folder / "startup.json"
        cfg = json.loads(schedule.read_bytes()) if schedule.is_file() else None
        if cfg is not None:
            check(cfg["jobs"] == jobs and list(map(uid, cfg["jobs"])) == list(map(uid, jobs)),
                  f"Schedule mismatch in {name}")
        boot = json.loads(startup.read_bytes()) if startup.is_file() else {}
        info = boot.get("info", {})
        ready = info.get("ready") is True and "error" not in boot
        startup_s = number(boot["seconds"]) if ready else None
        state = "ready" if ready else ("error" if startup.is_file() else "missing")
        phase = "cold" if ready and cfg is not None else "unknown"
        batch = []
        for job in jobs:
            key = uid(job)
            path = folder / (key + ".json")
            row = dict(shard=name, uid=key, task=job["task"], seed=job["seed"],
                       episode=job["episode"], status="missing")
            batch.append(row)
            if not path.is_file():
                phase = "unknown"
                continue
            raw = json.loads(path.read_bytes())
            check(raw["job"] == job and uid(raw["job"]) == key, f"Job mismatch in {name}/{key}")
            if cfg is not None:
                check(raw["mode"] == cfg["mode"], f"Mode mismatch in {name}/{key}")
            if "error" in raw:
                check("result" not in raw, f"Conflicting error and result in {name}/{key}")
                error = str(raw["error"])
                init = re.search(r"env\.reset\(|in (reset|_create|_app|_configuration)\b|\.make\(\*\*job", error)
                kind = error.strip().splitlines()[-1].split(":")[0] if error.strip() else ""
                row.update(status="init_error" if init else "runtime_error",
                           error_type=kind[:80] if re.fullmatch(r"[\w.]+", kind) else "unknown")
                if not init:
                    phase = "unknown"
                continue
            row.update(validate(raw, data["step_limits"][job["task"]]), phase=phase)
            if ready and cfg is not None:
                phase = "warm"
        shards[name] = dict(schedule_present=cfg is not None, startup=state, startup_s=startup_s,
                            gpu=info.get("gpu"), model=info.get("model"), **summarize(batch))
        records.extend(batch)
    summary = summarize(records)
    return dict(configurations=len(data["step_limits"]), uid_set_sha256=data["uid_set_sha256"],
                complete=summary["valid"] == len(records) and
                all(s["schedule_present"] and s["startup"] == "ready" for s in shards.values()),
                phase_rule=("First completed policy per shard is cold. Assumes no worker restart. "
                            "Missing startup or schedule, gaps and runtime errors leave phase unknown."),
                startup_s=distribution(s["startup_s"] for s in shards.values()),
                startup_states=dict(Counter(s["startup"] for s in shards.values())),
                summary=summary, shards=shards, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "runs", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.manifest, args.runs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
