"""Evaluate one seeded episode per native gym_aloha task using offline Qwen2.5-VL."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import perf_counter
import traceback

import cv2
import numpy as np
from PIL import Image

from airdive.api import Camera
from airdive.planner import PlanningError, Stream
from airdive.qwen import FrozenQwen
from airdive.run import digest, write
from . import policy


JOBS = [
    dict(suite="gym_aloha", task="AlohaTransferCube-v0", seed=2026,
         instruction="Transfer the red cube to the left robot gripper"),
    dict(suite="gym_aloha", task="AlohaInsertion-v0", seed=2026,
         instruction="Put the red peg into the blue socket"),
]


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    checksum = sha256()
    for package in ("airdive", "airdive_aloha"):
        for path in sorted((root / package).rglob("*.py")):
            checksum.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return checksum.hexdigest()


def camera(physics, rgb):
    """Use only the native top camera, adding metric depth at reset."""
    h, w = rgb.shape[:2]
    cid = physics.model.name2id("top", "camera")
    depth = physics.render(height=h, width=w, camera_id="top", depth=True)
    transform = np.eye(4)
    transform[:3, :3] = physics.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1., -1., -1.])
    transform[:3, 3] = physics.data.cam_xpos[cid]
    focal = .5*h / np.tan(.5*np.deg2rad(physics.model.cam_fovy[cid]))
    # Center the input on the common workspace to preserve small-object detail.
    radius = min(h, w)//4
    roi = np.s_[h//2-radius:h//2+radius, w//2-radius:w//2+radius]
    K = np.array([[focal, 0, radius-.5], [0, focal, radius-.5], [0, 0, 1.]])
    frame = Camera(rgb[roi].copy(), depth[roi].copy(), K, transform)
    metric = frame.depth[np.isfinite(frame.depth) & (frame.depth > 0)]
    if not metric.size or transform[2, 2] > -.999:
        raise ValueError("Expected a valid overhead depth image")
    table_z = float(transform[2, 3] - np.median(metric))
    return frame, table_z


def tips(physics):
    """Read the two robot calibration sites, in metres, for displacement timing."""
    return np.stack([physics.named.data.site_xpos[f"cali_{arm}_site1"]
                     for arm in ("left", "right")])


class NativeSteps:
    """Keep evaluation signals isolated from the joint controller."""
    def __init__(self, env, physics, start, initial):
        self.env, self.physics, self.start = env, physics, start
        self.origin = tips(physics)
        self.initial = np.array(initial, float).reshape(2, 7)
        self.budget = env.spec.max_episode_steps
        self.success = self.truncated = False
        self.motion = None
        self.moves, self.rewards = [], []

    def __call__(self, phase, action):
        if self.success or self.truncated or len(self.rewards) >= self.budget:
            raise RuntimeError("Native episode has finished")
        if not self.moves or phase != self.moves[-1]["phase"]:
            self.moves.append(dict(phase=phase, at_step=len(self.rewards), steps=0,
                                   start_ms=1000*(perf_counter()-self.start)))
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.rewards.append(float(reward))
        self.success = bool(info["is_success"])
        self.truncated = bool(truncated)
        if self.success != bool(terminated) or self.success != (reward == 4):
            raise RuntimeError("Unexpected native gym_aloha verdict")
        actual = tips(self.physics)
        now = 1000*(perf_counter()-self.start)
        self.moves[-1]["steps"] += 1
        self.moves[-1].update(actual=actual.tolist(), end_ms=now)
        if self.motion is None:
            displacement = np.linalg.norm(actual - self.origin, axis=1)
            # Do not credit drift of the inactive hand on a single-arm approach.
            delta = action.reshape(2, 7)[:, :6] - self.initial[:, :6]
            displacement[np.max(np.abs(delta), axis=1) < 1e-6] = 0
            i = int(displacement.argmax())
            if displacement[i] >= .001:
                self.motion = dict(ms=now, arm=("left", "right")[i], step=len(self.rewards),
                                   displacement_m=float(displacement[i]),
                                   origin=self.origin[i].tolist(), xyz=actual[i].tolist())
        done = self.success or self.truncated or len(self.rewards) == self.budget
        return np.asarray(obs["agent_pos"], float).reshape(2, 7), done


def run_policy(job, planner, frame, table, initial, steps):
    instruction = job["instruction"]
    insertion = "socket" in instruction
    servo = policy.Servo(initial, steps)
    trace = Stream()
    failure = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(planner.predict, frame.rgb, instruction, [], trace)
        try:
            source = policy.locate(frame, table, "red")
            socket = policy.locate(frame, table, "blue") if insertion else None
            policy.approach(servo.move, source, table, socket)
            plan = future.result()
            if plan.action != "pick":
                raise PlanningError("Bimanual transfer requires a pick plan")
            # Require the VLM to identify the source before descending. For
            # insertion it must also ground the blue receiving component.
            source = policy.locate(frame, table, "red", plan.source)
            if insertion:
                socket = policy.locate(frame, table, "blue", plan.destination)
            elif sum(plan.destination[::2]) >= 1000:
                raise PlanningError("Could not confirm the receiving hand")
            policy.manipulate(servo.move, source, table, socket)
        except PlanningError as exc:
            failure = str(exc)
        finally:
            other = future.exception()
            if other and not isinstance(other, PlanningError):
                raise other
    plan_log = asdict(trace)
    plan_log["start_ms"] = (plan_log.pop("started") - steps.start)*1000
    if failure:
        plan_log["rejected"] = failure
    return plan_log, failure


def episode(env, job, planner, start, image_path):
    obs, _ = env.reset(seed=job["seed"])
    physics = env.unwrapped._env.physics
    frame, table = camera(physics, obs["pixels"]["top"])
    t = perf_counter()
    steps = NativeSteps(env, physics, t, obs["agent_pos"])
    plan, failure = run_policy(job, planner, frame, table, obs["agent_pos"], steps)
    end = perf_counter()
    Image.fromarray(frame.rgb).save(image_path)
    result = dict(success=steps.success, score=max(steps.rewards, default=0.),
                  final_reward=steps.rewards[-1] if steps.rewards else None,
                  truncated=steps.truncated)
    return dict(result=result, steps=len(steps.rewards), rewards=steps.rewards,
                budget=steps.budget, failure=failure, plans=[plan], moves=steps.moves,
                motion=steps.motion, first_motion_ms=steps.motion["ms"] if steps.motion else None,
                first_move_ms=steps.moves[0]["start_ms"] if steps.moves else None,
                reset_s=t-start, seconds=end-t, end_to_end_s=end-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-python", required=True)
    args = parser.parse_args()
    import gymnasium as gym
    import gym_aloha  # noqa: F401  Register the native Gymnasium environments.

    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    schedule = dict(mode="overlap", jobs=JOBS, code=fingerprint(), size=448, max_plans=1,
                    device=os.getenv("AIRDIVE_DEVICE"), weights=str(args.weights.resolve()),
                    gym_aloha=version("gym_aloha"), gymnasium=version("gymnasium"),
                    mujoco=version("mujoco"), paced=False)
    path = out / "schedule.json"
    if path.exists() and json.loads(path.read_text()) != schedule:
        parser.error("Different code or settings in the output directory")
    write(path, schedule)
    todo = [j for j in JOBS if not (out / (digest(j)+".json")).exists()]
    if not todo:
        return
    start = perf_counter()
    planner = FrozenQwen(args.weights, args.model_python, schedule["size"])
    try:
        write(out / "startup.json", dict(info=planner.info, seconds=perf_counter()-start))
        for job in todo:
            uid = digest(job)
            record = dict(job=job, mode=schedule["mode"])
            start = perf_counter()
            try:
                env = gym.make(job["suite"]+"/"+job["task"], obs_type="pixels_agent_pos")
                try:
                    record.update(episode(env, job, planner, start, out / (uid+".png")))
                finally:
                    env.close()
                print(job["task"], record["result"], record["first_motion_ms"], record["failure"],
                      flush=True)
            except Exception:
                record["error"] = traceback.format_exc()
                print(record["error"], flush=True)
            write(out / (uid+".json"), record)
    finally:
        planner.close()


if __name__ == "__main__":
    main()
