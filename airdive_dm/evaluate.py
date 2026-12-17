"""Paced dm_control vision rollouts. Report the complete native return."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep
import traceback

import cv2
import numpy as np

from airdive.planner import PlanningError, Stream
from airdive.qwen import FrozenQwen
from airdive.run import digest, write
from . import jaco


# These tasks do not supply language. The evaluator provides a goal description
# and a referring expression, never the object's location or simulated state.
TASKS = {
    "reach_duplo_vision": ("reach", "the red construction brick"),
    "lift_brick_vision": ("lift", "the red construction brick"),
    "lift_large_box_vision": ("lift", "the large box"),
}


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for package in ("airdive", "airdive_dm"):
        for src in sorted((root/package).rglob("*.py")):
            sha.update(src.relative_to(root).as_posix().encode() + b"\0" + src.read_bytes())
    return sha.hexdigest()


def ground(planner, rgb, expression):
    trace = Stream()
    try:
        # The language front end maps "grab" to a single visual region request.
        box = planner.predict(rgb, "grab " + expression, [], trace).source
        reason = None
    except PlanningError as exc:
        box, reason = None, str(exc)
    info = asdict(trace)
    info.pop("started")
    return dict(box=box, rejected=reason, **info)


def goal_for(source, plane, operation, phase):
    target = source.top.copy()
    if phase == "approach":
        target[2] += .092
    elif operation == "reach":
        target[2] += .01
    elif phase == "lift":
        target[2] += .34
    else:
        target[2] = max(plane + .008, target[2] - .024)
    return target


def run(env, planner, operation, expression):
    env.reset()
    camera = jaco.observe(env.physics)
    arm = jaco.Jaco(env)
    origin = arm.position()
    dt = env.control_timestep()
    stamps, rewards, segments = [], [], []
    first_motion = first_distance = first_command = None
    phase = "approach"
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ground, planner, camera.rgb, expression)
        plane, found = jaco.proposals(camera)
        preview = found[0] if len(found) == 1 else None
        source = preview or jaco.select(found, future.result()["box"], camera, plane)
        if source is None:
            phase = "abstain"
        while True:
            if not segments or segments[-1]["phase"] != phase:
                segments.append(dict(phase=phase, at_step=len(rewards), steps=0))
            segment = segments[-1]
            if source is None:
                cmd = np.zeros(arm.spec.shape, arm.spec.dtype)
            else:
                target = goal_for(source, plane, operation, phase)
                segment["xyz"] = target.tolist()
                requested = phase in ("grasp", "lift")
                cmd = arm.command(target, source.axis, requested)
                if first_command is None:
                    first_command = (perf_counter() - start)*1000
            if stamps:
                wait = stamps[-1] + dt - perf_counter()
                if wait > 0:
                    sleep(wait)
            stamps.append(perf_counter())
            step = env.step(cmd)
            current = arm.position()
            distance = float(np.linalg.norm(current-origin))
            if first_motion is None and first_command is not None and distance >= .001:
                first_motion = (perf_counter()-start)*1000
                first_distance = distance
            segment["steps"] += 1
            segment["actual"] = current.tolist()
            rewards.append(float(step.reward))
            if step.last():
                break
            if len(rewards)*dt > 12:
                raise RuntimeError("Native episode timeout is disabled")
            if source is None:
                continue
            error = np.linalg.norm(current-target)
            if phase == "approach" and future.done() and error < .018:
                source = jaco.select(found, future.result()["box"], camera, plane)
                phase = "abstain" if source is None else "reach" if operation == "reach" else "lower"
            elif phase == "lower" and error < .014:
                phase = "grasp"
            elif phase == "grasp" and segment["steps"]*dt >= 1.2:
                phase = "lift"
        model = future.result()
    elapsed = perf_counter() - start
    return dict(instruction=operation+" "+expression, model=model, candidates=len(found),
                preview=preview is not None,
                source=asdict(source) | {"top": source.top.tolist()} if source else None,
                origin_xyz=origin.tolist(), first_command_ms=first_command, first_motion_ms=first_motion,
                first_motion_m=first_distance, segments=segments, steps=len(rewards), rewards=rewards,
                policy_s=elapsed, timestep_s=dt, control_hz=(len(stamps)-1)/(stamps[-1]-stamps[0])
                if len(stamps)>1 else None, result=dict(episode_return=float(sum(rewards)),
                mean_reward=float(np.mean(rewards)), peak_reward=max(rewards), final_reward=rewards[-1]))


def episode(job, planner):
    from dm_control import manipulation
    started = perf_counter()
    env = manipulation.load(**job)
    try:
        data = run(env, planner, *TASKS[job["environment_name"]])
        return dict(full_s=perf_counter() - started, **data)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--model-python", required=True)
    parser.add_argument("--task", action="append", choices=tuple(TASKS))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    jobs = [dict(environment_name=t, seed=args.seed) for t in args.task or TASKS]
    if args.seed < 0 or len(set(map(digest, jobs))) != len(jobs):
        parser.error("Expected distinct tasks and a nonnegative seed")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(jobs=jobs, code=fingerprint(), device=os.getenv("AIRDIVE_DEVICE"),
               suite="dm_control.manipulation", weights=str(args.weights.resolve()),
               camera=jaco.VIEW, rgbd_size=jaco.SIZE, paced=True)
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
                record = episode(job, planner)
                print(job["environment_name"], record["result"]["episode_return"], record["steps"],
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
