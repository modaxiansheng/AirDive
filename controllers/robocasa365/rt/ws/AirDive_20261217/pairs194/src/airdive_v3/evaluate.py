"""Evaluate constrained single-token skill planning, with optional real-time pacing."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import cv2
import numpy as np

from airdive.adapters import libero
from airdive.planner import PlanningError
from airdive.run import digest, write
from . import bowls, compound, fixtures, groceries
from airdive_v2.planner import Planner
from airdive_v2.servo import Servo
from airdive_v2.evaluate import Clock, ranked

SKILLS = {x.__name__.split(".")[-1]: x for x in (groceries, bowls, fixtures, compound)}


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for package in ("airdive", "airdive_v2", "airdive_v3"):
        for file in sorted((root / package).rglob("*.py")):
            sha.update(file.relative_to(root).as_posix().encode() + b"\0" + file.read_bytes())
    return sha.hexdigest()


class Hover(Exception):
    """Stop planning at the first waypoint, before any physical action."""


class Preview:
    done = False

    def __init__(self, env):
        self.env = env

    def move(self, arm, xyz, opening, yaw, phase, **kw):
        self.args = (arm, np.array(xyz), opening, yaw, phase)
        self.kw = kw
        raise Hover


class Continuation(Servo):
    """Reuse an executed approach only for an identical approved first command."""
    pending = None

    def move(self, arm, xyz, opening, yaw, phase, **kw):
        prev, self.pending = self.pending, None
        if prev:
            a, pos, op, angle, label = prev.args
            if ((arm, opening, yaw, phase) == (a, op, angle, label)
                    and kw == prev.kw and np.array_equal(xyz, pos)):
                return
        super().move(arm, xyz, opening, yaw, phase, **kw)


def preposition(obs, servo, text):
    """Only open, elevated, visually grounded approaches can overlap planning."""
    for name in ("bowls", "fixtures"):
        probe = Preview(servo.env)
        try:
            SKILLS[name].handle(obs, probe, text)
        except Hover:
            _, p, opening, _, _ = probe.args
            if opening == 1 and p[2] >= obs.table_z + .125:
                servo.move(*probe.args, **probe.kw)
                servo.pending = probe
                return name
            break
    return None


def episode(job, planner, pace):
    launch = time.perf_counter()
    env = libero.make(**job)
    try:
        obs = env.reset()
        state = hashlib.sha256(env._env.get_sim_state().tobytes()).hexdigest()
        instruction = " ".join(obs.instruction.strip(" .").lower().split())
        instruction_sha = hashlib.sha256(obs.instruction.encode()).hexdigest()
        moves, attempted = [], []
        selected, failure = None, None
        with ThreadPoolExecutor(max_workers=1) as pool:
            clock = Clock(env, pace)
            env._env.step = clock.step
            servo = Continuation(env, clock.start, moves)
            speculative = None
            future = pool.submit(planner.predict, instruction) if planner else None
            holds = 0
            try:
                # The wrist occludes objects under this camera. Clear the view while
                # the model selects a skill, keeping the fingers open.
                if groceries.items(instruction):
                    speculative = "uncover"
                    y = obs.arms["right"].xyz[1]
                    servo.move("right", np.array([-.315, y, obs.table_z+.29]), 1., 0.,
                               "uncover", limit=20, tolerance=.015)
                elif future:
                    speculative = preposition(obs, servo, instruction)
                if future and pace:
                    while not future.done() and not servo.done:
                        raw, _, done, _ = env._env.step(np.array([0.]*6+[-1.]))
                        env._raw = libero._sensors(raw, env._wrapped_images)
                        holds += 1
                        env.steps += 1
                        env._success = bool(done)
                        servo.done = env._success or env.steps >= env.max_steps
                choice = future.result() if future else None
                for name in ranked(choice):
                    if servo.done:
                        break
                    attempted.append(name)
                    if name != speculative:
                        servo.pending = None
                    before = env.steps
                    if SKILLS[name].handle(obs, servo, instruction):
                        selected = name
                        break
                    if env.steps > before:
                        failure = "incomplete skill"
                        break
                if selected is None and not failure:
                    failure = "no applicable skill"
            except PlanningError as exc:
                failure = str(exc)
                selected = attempted[-1] if attempted else None
                choice = future.result() if future else None
        t = time.perf_counter()
        stats = dict(model=choice, speculative=speculative, attempted=attempted, selected=selected, failure=failure,
                     holds=holds, instruction=instruction, instruction_sha=instruction_sha,
                     settled_state_sha=state,
                     first_command_ms=moves[0]["start_ms"] if moves else None,
                     first_motion_ms=clock.first, policy_s=t-clock.start, full_s=t-launch,
                     control_hz=(len(clock.intervals)/sum(clock.intervals) if clock.intervals else None),
                     steps=env.steps, budget=env.max_steps, moves=moves, result=env.result())
        return stats
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--python")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--paced", action="store_true")
    ap.add_argument("--rules", action="store_true", help="CPU ablation only")
    ap.add_argument("--mesa", action="store_true")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()
    if not args.rules and not (args.python and args.weights):
        ap.error("provide an existing model and interpreter, or request the rules ablation")
    if args.mesa:
        from scripts.audit_rim import software_renderer
        software_renderer()
    cv2.setNumThreads(1)
    jobs = [json.loads(s) for s in args.jobs.read_text().splitlines() if s.strip()]
    if not jobs or len(set(map(digest, jobs))) != len(jobs) or len({j["variant"] for j in jobs}) != 1:
        ap.error("need unique, nonempty jobs of one variant")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    schedule = dict(code=fingerprint(), jobs=jobs, model=str(args.weights) if not args.rules else None,
                    paced=args.paced, mesa=args.mesa, device=os.getenv("AIRDIVE_DEVICE"))
    cfg = out/"config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != schedule:
        raise RuntimeError("Code or settings changed. Use a new run directory.")
    write(cfg, schedule)
    todo = []
    for job in jobs:
        path = out / (digest(job)+".json")
        if not path.exists() or args.retry_errors and "error" in json.loads(path.read_text()):
            todo.append((job,path))
    if not todo:
        return
    start = time.perf_counter()
    planner = None if args.rules else Planner(args.python, args.weights)
    try:
        write(out/f"start-{time.time_ns()}.json", dict(seconds=time.perf_counter()-start,
                model=planner.info if planner else None, remaining=len(todo)))
        for job, path in todo:
            try:
                record = episode(job, planner, args.paced)
                print(job["suite"],job["task"],record["result"]["success"],
                      record["steps"],record["attempted"],record["failure"],
                      round(record["policy_s"],2), flush=True)
            except Exception:
                record = dict(error=traceback.format_exc())
                print(record["error"], flush=True)
                write(path,dict(job=job,**record))
                write(out/f"error-{path.stem}-{time.time_ns()}.json", dict(job=job,**record))
                if planner and planner.proc.poll() is not None:
                    raise
                continue
            write(path,dict(job=job,**record))
    finally:
        if planner:
            planner.close()


if __name__ == "__main__":
    main()
