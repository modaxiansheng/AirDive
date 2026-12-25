"""Run offline rollouts and write one atomic, inspectable record per scheduled trial."""
from __future__ import annotations

import argparse
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

from PIL import Image

from .control import rollout
from .planner import Planner
from .qwen import FrozenQwen


def adapter(job):
    suite = job["suite"]
    if suite.startswith("libero_"):
        return "libero"
    if suite in ("robotwin", "demo_clean", "demo_randomized"):
        return "robotwin"
    if suite == "robodojo":
        return suite
    raise ValueError(f"unknown suite {suite!r}")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def one(job, planner, args, trial):
    start = perf_counter()
    env = import_module(f"airdive.adapters.{adapter(job)}").make(**job)
    frames = []

    def capture(i, obs):
        frames.append(obs.camera.rgb.copy())

    try:
        obs = env.reset()
        reset = perf_counter()-start
        data = rollout(env, obs, planner, args.mode, args.max_plans,
                       capture if args.frames else None)
        data["reset_s"] = reset
        data["end_to_end_s"] = reset + data["seconds"]
        if args.frames:
            for i, rgb in enumerate(frames):
                Image.fromarray(rgb).save(args.output / f"{trial}-{i}.png")
        return data
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=["stream", "serial"], default="stream")
    ap.add_argument("--weights", type=Path, help="existing local Qwen2.5-VL-Instruct directory")
    ap.add_argument("--model-python", default=sys.executable)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18082")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--max-plans", type=int, default=4)
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()
    if args.max_plans < 1 or args.size < 56:
        ap.error("max-plans must be positive and size at least 56")
    jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
    if not jobs or len(set(map(digest, jobs))) != len(jobs):
        ap.error("empty or duplicate jobs")
    if len({(adapter(j), j.get("variant")) for j in jobs}) > 1:
        ap.error("use separate processes for distinct simulation environments")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(code.rglob("*.py")))).hexdigest()
    schedule = dict(mode=args.mode, max_plans=args.max_plans, size=args.size, code=fingerprint,
                    weights=str(args.weights.resolve()) if args.weights else args.endpoint,
                    device=os.getenv("AIRDIVE_DEVICE"), jobs=jobs)
    path = args.output / "schedule.json"
    if path.exists() and json.loads(path.read_text()) != schedule:
        ap.error("directory has a different schedule or code version")
    write(path, schedule)
    todo = []
    for job in jobs:
        trial = digest(job)
        record = args.output / (trial + ".json")
        if not record.exists() or (args.retry_errors and "error" in json.loads(record.read_text())):
            todo.append((job, trial))
    if not todo:
        return
    t = perf_counter()
    planner = (FrozenQwen(args.weights, args.model_python, args.size) if args.weights else
               Planner(args.endpoint, args.size))
    try:
        write(args.output / "startup.json", dict(seconds=perf_counter()-t, info=getattr(planner, "info", {})))
        for job, trial in todo:
            record = dict(job=job, mode=args.mode)
            try:
                record.update(one(job, planner, args, trial))
                print(trial, job["suite"], job["task"], record["result"], record["steps"],
                      round(record["seconds"], 3), [p["text"] for p in record["plans"]], flush=True)
            except Exception:
                record["error"] = traceback.format_exc()
                print(record["error"], file=sys.stderr, flush=True)
            write(args.output / (trial + ".json"), record)
            if "error" in record and args.fail_fast:
                raise SystemExit(1)
    finally:
        if hasattr(planner, "close"):
            planner.close()


if __name__ == "__main__":
    main()
