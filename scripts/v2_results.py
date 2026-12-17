"""Validate whole runs, including failures, and aggregate without cherry-picking."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from scripts import libero_inventory as inventory


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "v2-base40": "v2/base40",
    "v3-base40": "v2/base40",
    "native-base40": "v2/base40",
    "transfer-pro80": None,  # Historical subset, in the original execution order.
    "native-rules-base40": "v2/base40",
    "v3-rules-retest13": "v3/retest13",
    "v3-rules-retest6": "heldout/pro",
    "v3-rules-other80": "v3/pro_other80",
    "transfer-rules-pro80": "v2/pro_by_index",
    "transfer-rules-other80": "v3/pro_other80",
    "rules-base40": "v2/base40",
    "v3-rules-base40": "v2/base40",
    "v3-rules-new40": "v3/new40",
    "rules-pro80": "v2/pro_by_index",
    "v3-rules-pro80": "v2/pro_by_index",
}
CAPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def code_hash(root, run):
    """Hash files on disk without importing any simulator or model."""
    second = run.startswith("v2-") or run.startswith("rules-")
    packages = ["airdive", "airdive_v2"] + ([] if second else ["airdive_v3"])
    sha = hashlib.sha256()
    for pkg in packages:
        for path in sorted((root/pkg).rglob("*.py")):
            sha.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    if run.startswith(("native-", "transfer-")):
        sha = hashlib.sha256(sha.digest()+b"scripts/native_eval.py\0"+
                             (root/"scripts/native_eval.py").read_bytes())
    if run.startswith("transfer-"):
        sha = hashlib.sha256(sha.digest())
        for path in sorted((root/"airdive_transfer").glob("*.py")):
            sha.update(b"airdive_transfer/" + path.name.encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def load(path):
    return json.loads(path.read_text())


def digest(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


def stats(values):
    data = [float(x) for x in values if x is not None]
    if not data:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    if not np.isfinite(data).all():
        raise ValueError("Non-finite statistic")
    return {"n": len(data), "mean": round(mean(data), 5), "p50": round(median(data), 5),
            "p95": round(float(np.percentile(data, 95)), 5)}


def by_group(rows, key):
    out = {}
    for group in sorted({key(r) for r in rows}):
        selected = [r for r in rows if key(r) == group]
        out[group] = [sum(r["success"] for r in selected), len(selected)]
    return out


def flatten(run, uid, raw):
    job = raw["job"]
    error = raw.get("error")
    if not error:
        if not 0 <= raw["steps"] <= raw["budget"]:
            raise ValueError(f"Step budget violated in {run}/{uid}")
        if type(raw["result"]["success"]) is not bool:
            raise TypeError("The simulator's verdict must be boolean")
    success = False if error else raw["result"]["success"]
    model = raw.get("model") or {}
    reason = ("execution error" if error else raw.get("failure") or
              ("" if success else "budget exhausted" if raw["steps"] >= raw["budget"]
               else "native check failed"))
    moves = raw.get("moves", [])
    first_goal = next((m["start_ms"] for m in moves if m["phase"] != "uncover"), None)
    return dict(run=run, uid=uid, **job, success=success, failure=reason,
                directed_command_ms=first_goal, cleared_view=bool(moves and moves[0]["phase"]=="uncover"),
                last_phase=moves[-1]["phase"] if moves else None,
                last_opening_command=moves[-1]["opening"] if moves else None,
                route=model.get("route"), chosen=raw.get("selected"),
                speculative=raw.get("speculative"), peak_mib=model.get("peak_mib"),
                model_ms=model.get("model_ms"), request_ms=model.get("request_ms"),
                **{k: raw.get(k) for k in ("instruction", "instruction_sha", "settled_state_sha",
                    "steps", "holds", "budget", "first_command_ms", "first_motion_ms",
                    "policy_s", "full_s", "control_hz")})


def check_trace(raw):
    if "error" in raw:
        return
    j = raw["job"]
    family = j["suite"].rsplit("_", 1)[0] if j["variant"] == "pro" else j["suite"]
    if raw["budget"] != CAPS[family] or raw["result"]["settling_steps"] != 10:
        raise ValueError("Protocol differs from declared budget or warm-up")
    if raw["result"]["variant"] != j["variant"] or raw["policy_s"] > raw["full_s"]:
        raise ValueError("Inconsistent execution record")
    moves = raw["moves"]
    consumed, last_ms = 0, 0.
    for move in moves:
        if move["at_step"] < consumed or not last_ms <= move["start_ms"] <= move["end_ms"]:
            raise ValueError("Non-monotone trace")
        consumed = move["at_step"] + move["steps"]
        last_ms = move["end_ms"]
    if (consumed > raw["steps"] or raw["holds"] + sum(m["steps"] for m in moves) != raw["steps"]
            or last_ms > raw["policy_s"]*1000 + .01):
        raise ValueError("Unaccounted steps or elapsed time")


def read_run(directory, expected, *, verify=False):
    cfg = load(directory / "config.json")
    jobs = cfg["jobs"]
    if not jobs or jobs != expected or len({digest(j) for j in jobs}) != len(jobs):
        raise ValueError(f"Invalid roster or order for {directory}")
    rows = []
    for job in jobs:
        uid = digest(job)
        record = load(directory / f"{uid}.json")
        if record["job"] != job:
            raise ValueError("Mismatched job in " + uid)
        if verify:
            check_trace(record)
        if not record.get("error") and bool(cfg["model"]) != bool(record.get("model")):
            raise ValueError("Mixed model and rule results in " + uid)
        rows.append(flatten(directory.name, uid, record))
    return cfg, rows


def asset_key(job):
    suffix = "-i0" if job["variant"] == "base" else ""
    return f"{job['suite']}-{job['task']:02d}{suffix}"


def summarize(rows):
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    selected = [r for r in rows if r["chosen"] and r["route"]]
    timing = {field: stats(r[field] for r in rows) for field in
              ("first_command_ms", "directed_command_ms", "first_motion_ms", "request_ms", "model_ms",
               "control_hz", "policy_s", "full_s", "steps")}
    timing["successful_s"] = stats(r["policy_s"] for r in rows if r["success"])
    timing["after_uncover_ms"] = stats(r["directed_command_ms"] for r in rows if r["cleared_view"])
    result = dict(successes=successes, episodes=n, pct=100*successes/n,
                  with_motion=timing["first_motion_ms"]["n"],
                  failures=dict(Counter(r["failure"] for r in rows if not r["success"])),
                  per_suite=by_group(rows, lambda r: r["suite"]), timing=timing,
                  planner_calls=sum(bool(r["route"]) for r in rows),
                  cleared_view=sum(r["cleared_view"] for r in rows),
                  holds=sum(r["holds"] or 0 for r in rows),
                  success_at_closed_place=sum(r["success"] and (r["last_phase"] or "").startswith("place") and
                                              r["last_opening_command"]==0 for r in rows),
                  dispatched_with_model=len(selected),
                  first_choice_used=sum(r["chosen"] == r["route"] for r in selected),
                  max_peak_mib=max((r["peak_mib"] for r in rows if r["peak_mib"]), default=None))
    if rows[0]["variant"] == "pro":
        result["per_change"] = by_group(rows, lambda r: r["suite"].rsplit("_", 1)[-1])
        result["per_family"] = by_group(rows, lambda r: r["suite"].rsplit("_", 1)[0])
    return result


