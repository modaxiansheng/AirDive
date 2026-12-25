"""Run small, seeded RoboCasa365 trials using the frozen visual planner."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import traceback

import cv2

from airdive.control import rollout
from airdive.qwen import FrozenQwen
from airdive.run import digest, write
from . import adapter


DEFAULT_TASKS = ("CloseBlenderLid", "CloseDrawer", "PickPlaceCounterToSink")


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for package in ("airdive", "airdive_casa"):
        for src in sorted((root / package).rglob("*.py")):
            sha.update(src.relative_to(root).as_posix().encode() + b"\0" + src.read_bytes())
    return sha.hexdigest()


def episode(job, planner, max_plans):
    launch = perf_counter()
    env = adapter.make(**job)
    try:
        obs = env.reset()
        record = rollout(env, obs, planner, mode="stream", max_plans=max_plans)
        record.update(env.timing(), instruction=obs.instruction,
                      reset_s=env.start-launch, full_s=perf_counter()-launch,
                      first_command_ms=record["first_move_ms"])
        return record
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--model-python", required=True)
    parser.add_argument("--task", action="append")
    parser.add_argument("--split", choices=("pretrain", "target"), default="pretrain")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-plans", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    jobs = [dict(task=t, split=args.split, seed=args.seed) for t in args.task or DEFAULT_TASKS]
    if args.seed < 0 or args.max_plans < 1 or len(set(map(digest, jobs))) != len(jobs):
        parser.error("Expected distinct tasks, nonnegative seed and positive plan count")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(jobs=jobs, code=fingerprint(), device=os.getenv("AIRDIVE_DEVICE"), suite="robocasa365",
               weights=str(args.weights.resolve()), max_plans=args.max_plans, paced=True, mode="stream")
    path = out/"config.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        parser.error("Changed experiment settings require a new output directory")
    write(path, cfg)
    todo = [(job, out/(digest(job)+".json")) for job in jobs]
    todo = [(j, p) for j, p in todo if not p.exists()]
    if not todo:
        return
    start = perf_counter()
    planner = FrozenQwen(args.weights, args.model_python)
    try:
        write(out/f"start-{os.getpid()}.json", dict(model=planner.info, seconds=perf_counter()-start))
        for job, path in todo:
            try:
                record = episode(job, planner, args.max_plans)
                print(job["task"], record["result"]["success"], record["steps"],
                      record["first_motion_ms"], flush=True)
            except Exception:
                record = dict(error=traceback.format_exc())
                print(record["error"], flush=True)
            write(path, dict(job=job, **record))
            if planner.proc.poll() is not None:
                raise RuntimeError("Visual model worker stopped")
    finally:
        planner.close()


if __name__ == "__main__":
    main()
