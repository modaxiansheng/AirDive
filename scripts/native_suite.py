"""Seeded robosuite Panda Lift and Stack with a frozen RGB planner and depth servo."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import time
import traceback

import cv2
import numpy as np

from airdive.adapters.libero import _action, _camera, _support
from airdive.api import Arm
from airdive.control import Servo
from airdive.geometry import crop
from airdive.language import roles
from airdive.planner import PlanningError, Stream
from airdive.qwen import FrozenQwen
from airdive.run import digest, write


INSTRUCTIONS = {"Lift": "Pick up the red cube",
                "Stack": "Stack the red cube on the green cube"}
JOBS = [dict(task=task, seed=seed) for task in INSTRUCTIONS for seed in (7, 8, 9)]
SIZE = 384
LIMIT = 1000
SETTLE = 10


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    h = sha256()
    for path in [*sorted((root/"airdive").rglob("*.py")), Path(__file__).resolve()]:
        h.update(path.relative_to(root).as_posix().encode()+b"\0"+path.read_bytes())
    return h.hexdigest()


def make(job):
    import robosuite as rs

    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    extra = {}
    if hasattr(rs, "load_composite_controller_config"):
        controller = rs.load_composite_controller_config(controller="BASIC")
        parts = controller["body_parts"]
        if parts.get("arms", parts)["right"]["type"] != "OSC_POSE":
            raise RuntimeError("Panda requires OSC_POSE")
        extra["seed"] = seed
    else:
        controller = rs.load_controller_config(default_controller="OSC_POSE")
    return rs.make(job["task"], robots="Panda", controller_configs=controller,
                   use_object_obs=False, use_camera_obs=False, has_renderer=False,
                   has_offscreen_renderer=True, control_freq=20, horizon=LIMIT,
                   reward_shaping=False, ignore_done=False, **extra)


@dataclass
class Cube:
    xy: np.ndarray
    top: float
    yaw: float
    box: tuple


def cubes(frame, support):
    """Fit the visible horizontal face of each coloured component in metric space."""
    points, valid = crop(frame, (0, 0, 1000, 1000))
    z = points[:, :, 2]-support
    rgb = frame.rgb.astype(np.float32)
    h, w = z.shape
    groups = {}
    for channel, colour in enumerate(("red", "green")):
        wanted = rgb[:, :, channel]
        other = np.maximum(rgb[:, :, 1-channel], rgb[:, :, 2])
        mask = valid & (z > .007) & (z < .09) & (wanted > 1.15*other) & (wanted > 25)
        n, regions, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        found = []
        for i in range(1, n):
            x, y, dx, dy, area = stats[i]
            if area < 40:
                continue
            xyz = points[regions == i]
            top = float(np.quantile(xyz[:, 2], .93))
            face = xyz[abs(xyz[:, 2]-top) < .0015, :2]
            if len(face) < 24:
                continue
            xy, span, degrees = cv2.minAreaRect(np.ascontiguousarray(face, np.float32))
            if not (.018 < min(span) <= max(span) < .084 and min(span) > .65*max(span)):
                continue
            yaw = float(np.deg2rad((degrees+45.) % 90.-45.))
            box = tuple(1000.*np.array([x, y, x+dx, y+dy]) / [w, h, w, h])
            found.append(Cube(np.asarray(xy), top, yaw, box))
        groups[colour] = found
    return groups


def overlap(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    common = max(0., min(x1, u1)-max(x0, u0))*max(0., min(y1, v1)-max(y0, v0))
    return float(common/((x1-x0)*(y1-y0)+(u1-u0)*(v1-v0)-common))


def select(options, region):
    """Let the visual planner disambiguate candidates. Never guess between tied boxes."""
    if not options:
        raise PlanningError("No graspable cube face")
    scores = [overlap(c.box, region) if region is not None else 0. for c in options]
    best = int(np.argmax(scores))
    if len(scores) > 1 and scores[best] - sorted(scores)[-2] < .05:
        raise PlanningError("Ambiguous visual grounding")
    return options[best], scores[best]


def candidates(scene, instruction):
    """Parse explicit colour references for the preview and for visual verification."""
    _, objects = roles(instruction)
    found = []
    for obj in objects:
        colours = [c for c in scene if c in obj.split()]
        found.append(scene[colours[0]] if len(colours) == 1 else sum(scene.values(), []))
    return found


class Feedback:
    def __init__(self, native, raw):
        self.native, self.raw = native, raw
        self.robot = native.robots[0]
        site = self.robot.eef_site_id
        self.site = site["right"] if isinstance(site, dict) else site
        self.max_steps = native.horizon
        self.steps, self.success = 0, False
        self.actions = []
        self.motion = None
        self.origin = self.proprio()["right"].xyz
        self.start = time.perf_counter()

    def proprio(self):
        xyz = self.native.sim.data.site_xpos[self.site].copy()
        key = next(k for k in self.raw if k.startswith("robot0_") and k.endswith("gripper_qpos"))
        q = self.raw[key]
        return {"right": Arm(xyz, float(np.clip(abs(q[0]-q[1])/.08, 0., 1.)))}

    def step(self, goal):
        if self.success or self.steps >= self.max_steps:
            raise RuntimeError("Episode finished")
        rotation = self.native.sim.data.site_xmat[self.site].reshape(3, 3)
        basis = None
        if isinstance(self.robot.eef_site_id, dict):
            cc = self.robot.composite_controller
            ref = cc.part_controllers["right"].input_ref_frame
            if ref == "base":
                basis = cc.get_controller_base_pose("right")[1]
            elif ref != "world":
                raise RuntimeError("Unknown arm reference frame")
        action = _action(goal, self.proprio()["right"].xyz, rotation, basis)
        if self.actions:
            wait = self.last+.05-time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        self.last = time.perf_counter()
        self.raw, _, done, _ = self.native.step(action)
        self.steps += 1
        xyz = self.proprio()["right"].xyz
        distance = float(np.linalg.norm(xyz-self.origin))
        elapsed = 1000*(time.perf_counter()-self.start)
        self.actions.append(dict(start_ms=1000*(self.last-self.start), end_ms=elapsed,
                                 action=action.tolist(), xyz=xyz.tolist()))
        if self.motion is None and distance >= .001:
            self.motion = dict(step=self.steps, ms=elapsed, displacement_m=distance,
                               arm="right", origin=self.origin.tolist(), xyz=xyz.tolist())
        self.success = bool(self.native._check_success())
        return self.success or bool(done) or self.steps >= self.max_steps


def execute(servo, source, dest, floor, confidence):
    """If RGB and depth disagree, approach vertically from greater clearance."""
    yaw = source.yaw
    pinch = max(.015, (source.top-floor)*.5)
    grasp = np.r_[source.xy, floor+pinch]
    high = floor + (.135 if confidence >= .15 else .17)
    servo.move("right", np.r_[source.xy, high], 1., yaw, "align", tolerance=.004)
    servo.move("right", grasp, 1., yaw, "lower", tolerance=.003)
    servo.move("right", grasp, 0., yaw, "grasp", dwell=10)
    servo.move("right", np.r_[source.xy, high], 0., yaw, "raise")
    if servo.done or dest is None:
        return
    if servo.env.proprio()["right"].opening < .12:
        raise PlanningError("Empty grasp")
    aligned = yaw + (dest.yaw-yaw+np.pi/4) % (np.pi/2)-np.pi/4
    goal = np.r_[dest.xy, dest.top+pinch+.005]
    servo.move("right", np.r_[dest.xy, high], 0., aligned, "carry", tolerance=.004)
    servo.move("right", goal, 0., aligned, "place", tolerance=.003)
    servo.move("right", goal, 1., aligned, "release", dwell=10)
    servo.move("right", np.r_[dest.xy, high], 1., aligned, "withdraw")


def episode(job, planner):
    import robosuite

    launch = time.perf_counter()
    native = make(job)
    try:
        raw = native.reset()
        if native.action_dim != 7:
            raise RuntimeError("Expected Panda 7D OSC_POSE")
        for _ in range(SETTLE):
            raw, _, stopped, _ = native.step(np.r_[np.zeros(6), -1.])
            if stopped or native._check_success():
                raise RuntimeError("Unexpected termination during settling")
        rgb, depth = native.sim.render(width=SIZE, height=SIZE, camera_name="agentview", depth=True)
        camera = _camera(native.sim, rgb, depth, True)
        instruction = INSTRUCTIONS[job["task"]]
        moves, detail = [], dict(instruction=instruction, at_step=0)
        failure = None
        with ThreadPoolExecutor(max_workers=1) as pool:
            env = Feedback(native, raw)
            servo = Servo(env, env.start, moves)
            stream = Stream()
            future = pool.submit(planner.predict, camera.rgb, instruction, [], stream)
            floor = _support(camera)
            choices = candidates(cubes(camera, floor), instruction)
            try:
                if len(choices[0]) == 1:
                    preview = choices[0][0]
                    servo.move("right", np.r_[preview.xy, floor+.16], 1., preview.yaw, "approach")
            except PlanningError as exc:
                failure = str(exc)
            try:
                plan = future.result()
                detail.update(asdict(plan))
            except PlanningError as exc:
                plan = None
                detail["rejected"] = str(exc)
            try:
                if failure:
                    raise PlanningError(failure)
                source, score = select(choices[0], plan.source if plan else None)
                detail.update(source_xy=source.xy.tolist(), source_iou=score)
                dest = None
                if len(choices) > 1:
                    dest, dst_score = select(choices[1], plan.destination if plan else None)
                    detail.update(receiver_xy=dest.xy.tolist(), destination_iou=dst_score)
                    score = min(score, dst_score)
                detail.update(grounding_iou=score, conservative_clearance=score < .15)
                execute(servo, source, dest, floor, score)
            except PlanningError as exc:
                failure = str(exc)
        stop = time.perf_counter()
        detail.update(asdict(stream))
        detail["start_ms"] = (detail.pop("started")-env.start)*1000
        gaps = np.diff([a["start_ms"] for a in env.actions])
        command = env.actions[0]["start_ms"] if env.actions else None
        return dict(instruction=instruction, plans=[detail], moves=moves, actions=env.actions,
                    initial_rgb_sha=sha256(camera.rgb.tobytes()).hexdigest(),
                    initial_depth_sha=sha256(camera.depth.tobytes()).hexdigest(),
                    origin_xyz=env.origin.tolist(), steps=env.steps, budget=env.max_steps,
                    failure=failure, motion=env.motion, first_move_ms=command, first_command_ms=command,
                    first_motion_ms=env.motion["ms"] if env.motion else None,
                    first_motion_m=env.motion["displacement_m"] if env.motion else None,
                    seconds=stop-env.start, policy_s=stop-env.start, full_s=stop-launch,
                    reset_s=env.start-launch, end_to_end_s=stop-launch,
                    control_hz=float(1000/gaps.mean()) if len(gaps) else None,
                    tick_period_p99_ms=float(np.percentile(gaps, 99)) if len(gaps) else None,
                    result=dict(success=env.success, camera="agentview", depth=True, table_z=floor,
                                controller="OSC_POSE", settling_steps=SETTLE, robot="Panda",
                                version=robosuite.__version__))
    finally:
        native.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-python", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    cfg = dict(jobs=JOBS, code=fingerprint(), device=os.getenv("AIRDIVE_DEVICE"), suite="robosuite",
               weights=str(args.weights.resolve()), max_plans=1, paced=True, mode="stream",
               control_freq=20, size=448, camera_size=SIZE, controller="OSC_POSE", robot="Panda",
               model_python=str(Path(args.model_python).absolute()), motion_threshold_m=.001,
               instructions=INSTRUCTIONS, settling_steps=SETTLE, horizon=LIMIT)
    path = out/"config.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        parser.error("Configuration mismatch")
    write(path, cfg)
    todo = [(job, out/(digest(job)+".json")) for job in JOBS]
    todo = [(j, p) for j, p in todo if not p.exists() or "error" in json.loads(p.read_text())]
    if not todo:
        return
    start = time.perf_counter()
    planner = FrozenQwen(args.weights, args.model_python)
    try:
        write(out/f"start-{time.time_ns()}.json", dict(model=planner.info, seconds=time.perf_counter()-start))
        for job, path in todo:
            try:
                record = episode(job, planner)
                print(job, record["result"]["success"], record["steps"], record["first_motion_ms"], flush=True)
            except Exception:
                record = dict(error=traceback.format_exc())
                write(out/f"error-{path.stem}-{time.time_ns()}.json", dict(job=job, **record))
                print(record["error"], flush=True)
            write(path, dict(job=job, **record))
            if planner.proc.poll() is not None:
                raise RuntimeError("Model worker stopped")
    finally:
        planner.close()


if __name__ == "__main__":
    main()
