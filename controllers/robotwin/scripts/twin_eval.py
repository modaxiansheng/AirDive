"""RoboTwin tabletop controller with RGB-D candidates and measured EE trajectories.

Use the original runner and simulator boundary. Only a visually selected high,
open approach can precede the model result. Contact, transport and hand changes
use the resolved plan and measured gripper state.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from airdive import run
from airdive.adapters import robotwin
from airdive.api import Target
from airdive.geometry import choose_arm, crop
from airdive.planner import PlanningError, Stream
from scripts import motion_eval


@dataclass
class Part:
    box: tuple
    xy: np.ndarray
    cap: np.ndarray
    height: float
    size: np.ndarray
    yaw: float
    rim: float = 0.


def parts(obs):
    cloud, ok = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[:, :, 2] - obs.table_z
    mask = ok & (z > .004) & (z < .245)
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for k in range(1, n):
        x, y, dx, dy, count = stats[k]
        if count < 26 or min(dx, dy) < 3:
            continue
        points = cloud[labels == k]
        lo, top = np.quantile(points[:, 2], [.03, .994])
        if lo > obs.table_z+.085 or top < obs.table_z+.012:
            continue
        xy = np.ascontiguousarray(points[:, :2], dtype=np.float32)
        center, sides, angle = cv2.minAreaRect(xy)
        size = np.sort(sides)
        if size[0] < .006 or size[1] > .48:
            continue
        high = xy[points[:, 2] >= top-.004]
        if len(high) < 3:
            continue
        cap = np.median(high, axis=0)
        # Estimate the centre of an open vessel from the visible rim. This
        # works when the frame cuts off one edge of a bowl.
        rim = 0.
        if len(high) >= 20:
            p = high.astype(float)
            v = np.linalg.lstsq(np.c_[2*p, np.ones(len(p))], (p*p).sum(1), rcond=None)[0]
            radii = np.linalg.norm(p-v[:2], axis=1)
            radius = float(np.median(radii))
            if (.037 < radius < .114 and np.median(abs(radii-radius)) < .005
                    and np.linalg.norm(np.ptp(p, axis=0)) > 1.8*radius):
                center, rim = v[:2], radius
        yaw = np.deg2rad(angle) - (np.pi/2 if sides[0] < sides[1] else 0.)
        box = np.array([x, y, x+dx, y+dy]) * 1000 / [w, h, w, h]
        yield Part(tuple(box.tolist()), np.asarray(center), cap, float(top-obs.table_z),
                   size, float(yaw), rim)


def overlap(a, b):
    if a is None or b is None:
        return 0.
    a, b = np.array(a), np.array(b)
    area = np.prod(np.maximum(0., np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])))
    return float(area / max(1e-8, np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area))


def operation(text):
    text = text.lower()
    if "stack" in text and "bowl" in text:
        return "bowl", "grab one of the bowls"
    if re.search(r"\bcan\b", text) and "basket" in text:
        return "can", "pick up the can and put it in the basket"
    if any(verb in text for verb in ("click", "press", "tap")):
        for name in ("bell", "stapler"):
            if name in text:
                return name, "press the " + name
    return None, None


def score(p, kind, hint):
    """Compare observed metric dimensions to broad category priors."""
    short, long = p.size
    h = p.height
    if kind == "stapler":
        if not (.009 < short < .065 and .054 < long < .185 and long > 1.75*short and h < .102):
            return None
        typical = (.026, .108, .044)
    elif kind == "bell":
        if not (.032 < short < .15 and long < .18 and h < .121 and long < 1.9*short):
            return None
        typical = (.091, .098, .057)
    elif kind == "bowl":
        if not (.062 < short < .195 and long < .21 and .024 < h < .119):
            return None
        typical = (.14, .14, .058)
    elif kind == "can":
        if not (.024 < short < .104 and long < .135 and .06 < h < .163):
            return None
        typical = (.056, .062, .105)
    elif kind == "basket":
        if not (short > .085 and long > .14 and h > .061):
            return None
        typical = (.18, .24, .14)
    else:
        raise ValueError(kind)
    shape = float(np.sum(np.abs(np.log(np.array([short, long, h])/typical))))
    return 1.65*overlap(p.box, hint) - shape + (1.7 if kind == "bowl" and p.rim else 0.)


def resolve(scene, kind, src=None, dst=None):
    def best(name, hint, exclude=None):
        options = []
        for p in scene:
            if exclude is not None and (p is exclude or overlap(p.box, exclude.box) > .45
                                        or np.linalg.norm(p.xy-exclude.xy) < .08):
                continue
            fit = score(p, name, hint)
            if fit is not None:
                options.append((fit, p))
        if not options:
            raise PlanningError("no distinct RGB-D candidate for " + name)
        return max(options, key=lambda pair: pair[0])[1]

    source = best(kind, src)
    if kind in ("bell", "stapler"):
        return source, None
    # A second reference to the first component cannot designate a destination.
    if overlap(src, dst) > .6:
        dst = None
    return source, best("basket" if kind == "can" else "bowl", dst, source)


def press_from_image(obs, kind, box):
    """Back-project a visual cue when the actuator lacks a usable depth return."""
    camera = obs.camera
    h, w = camera.depth.shape
    x, y, u, v = np.array(box) * [w, h, w, h] / 1000.
    if not (4 < min(u-x, v-y) and max(u-x, v-y) < .48*max(w, h)):
        raise PlanningError("implausible visual press region")
    height = .05 if kind == "bell" else .042
    ray = camera.T[:3, :3] @ np.linalg.solve(camera.K, [(x+u)/2, (y+v)/2, 1.])
    origin = camera.T[:3, 3]
    if ray[2] > -.25:
        raise PlanningError("camera ray misses work surface")
    center = origin + ray*((obs.table_z+.65*height-origin[2])/ray[2])
    return Part(tuple(box), center[:2], center[:2], height, np.zeros(2), 0.)


@dataclass
class Reach(Target):
    lean: float = 0.
    direction: float = 0.


_upright = robotwin._action


def action(target, poses, openings):
    """When the upright wrist stalls, incline the approach axis about the pads."""
    cmd = _upright(target, poses, openings)
    if not getattr(target, "lean", 0.):
        return cmd
    sub = cmd.reshape(2, 8)[robotwin._ARMS.index(target.arm)]
    tcp = robotwin._pinch(sub)
    axis = np.array([np.sin(target.direction), -np.cos(target.direction), 0.])
    rot = Rotation.from_rotvec(axis * target.lean) * Rotation.from_quat(np.roll(sub[3:7], -1))
    sub[:3] = tcp - robotwin._PAD * rot.as_matrix()[:, 0]
    sub[3:7] = np.roll(rot.as_quat(), 1)
    return cmd


class Feedback:
    def __init__(self, measured):
        self.env, self.log, self.done = measured, [], False
        self.lean = {}

    def move(self, arm, xyz, opening, yaw, phase, *, dwell=1, tolerance=.008):
        if self.done:
            return
        xyz = np.asarray(xyz, dtype=float)
        env = self.env
        state = env.proprio()[arm]
        if not np.isfinite([*xyz, yaw]).all() or np.linalg.norm(xyz-state.xyz) > .9:
            raise PlanningError("unreachable waypoint")
        entry = dict(phase=phase, arm=arm, xyz=xyz.tolist(), opening=opening,
                     yaw=float(yaw), at_step=env.steps, start_ms=(perf_counter()-env.start)*1000)
        self.log.append(entry)
        lean, direction = self.lean.get(arm, (0., 0.))
        origin = env.origin[arm]
        dist = np.linalg.norm(state.xyz-xyz)
        for i in range(7):
            self.done = env.step(Reach(arm, xyz, opening, yaw, lean, direction))
            state = env.proprio()[arm]
            remaining = np.linalg.norm(state.xyz-xyz)
            if self.done or (remaining <= tolerance and i+1 >= dwell):
                break
            if remaining > tolerance and dist-remaining < .002:
                if phase in ("grasp", "release", "press") or lean >= .52:
                    break
                direction = float(np.arctan2(xyz[1]-origin[1], xyz[0]-origin[0]))
                lean += .27
            dist = remaining
        entry.update(steps=env.steps-entry["at_step"], actual=state.xyz.tolist(),
                     aperture=float(state.opening), error_m=float(remaining),
                     lean=lean, end_ms=(perf_counter()-env.start)*1000)
        if not self.done and remaining > .024 and phase != "press":
            raise PlanningError(f"{phase} stalled, error {remaining:.3f} m")
        self.lean[arm] = (lean, direction)


def approach(obs, kind, src, dst):
    arm = choose_arm(obs, src.xy)
    xy, yaw = src.xy.copy(), src.yaw
    if kind in ("bell", "stapler"):
        xy = src.cap if kind == "bell" else .6*src.cap+.4*src.xy
        if kind == "bell":
            yaw = 0.
    elif kind == "bowl":
        # Pinch the wall on the side closest to the carrying arm at release.
        v = obs.arms[arm].xyz[:2] - dst.xy
        v /= max(np.linalg.norm(v), .001)
        xy += v*((src.rim or src.size.mean()/2) - .004)
        yaw = float(np.arctan2(v[1], v[0])-np.pi/2)
    else:
        yaw = 0.
    high = obs.table_z + max(.107, src.height+.048)
    return arm, np.r_[xy, high], yaw


def finish(obs, servo, kind, src, dst, pose, attempt):
    arm, hover, yaw = pose
    z = obs.table_z
    xy = hover[:2]
    if kind in ("bell", "stapler"):
        p = xy if not attempt else src.xy
        servo.move(arm, np.r_[p, z+src.height+.035], 0., yaw, "prepare", dwell=2)
        servo.move(arm, np.r_[p, z+max(.008, src.height-.019)], 0., yaw, "press")
        servo.move(arm, hover, 1., yaw, "retract")
        return
    bowl = kind == "bowl"
    pinch = max(.017, src.height-.022 if bowl else .55*src.height)
    goal = dst.xy + xy - src.xy
    clear = z+dst.height+pinch+.028
    servo.move(arm, np.r_[xy, z+pinch], 1., yaw, "lower")
    servo.move(arm, np.r_[xy, z+pinch], 0., yaw, "grasp", dwell=3)
    servo.move(arm, np.r_[xy, clear], 0., yaw, "lift")
    if servo.done:
        return
    if servo.env.proprio()[arm].opening < .025:
        raise PlanningError("empty lift")
    servo.move(arm, np.r_[goal, clear], 0., yaw, "transport")
    place = np.r_[goal, z+dst.height+pinch+.008]
    servo.move(arm, place, 0., yaw, "place")
    servo.move(arm, place, 1., yaw, "release", dwell=3)
    servo.move(arm, np.r_[goal, clear+.012], 1., yaw, "retract")
    if not servo.done and not bowl and "lift" in obs.instruction.lower():
        other = "left" if arm == "right" else "right"
        toward = obs.arms[other].xyz[:2]-dst.xy
        toward /= max(.001, np.linalg.norm(toward))
        edge = dst.xy + toward*(dst.size[0]/2-.004)
        ang = float(np.arctan2(toward[1], toward[0])-np.pi/2)
        servo.move(other, np.r_[edge, z+dst.height+.044], 1., ang, "basket approach")
        servo.move(other, np.r_[edge, z+dst.height-.023], 1., ang, "lower")
        servo.move(other, np.r_[edge, z+dst.height-.023], 0., ang, "grasp", dwell=3)
        servo.move(other, np.r_[edge, z+dst.height+.103], 0., ang, "basket lift")


def ground(planner, obs, query, trace):
    try:
        return planner.predict(obs.camera.rgb, query, [], trace)
    except PlanningError:
        return None


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    kind, query = operation(obs.instruction)
    if kind is None:
        return motion_eval.rollout(env, obs, planner, mode, max_plans, save_frame)
    measured = motion_eval.Measured(env, obs.arms)
    servo = Feedback(measured)
    calls = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(max_plans):
            if servo.done:
                break
            if i:
                obs = env.observe()
            if save_frame:
                save_frame(i, obs)
            trace = Stream()
            detail = dict(instruction=obs.instruction, query=query, at_step=env.steps, action=kind)
            future = pool.submit(ground, planner, obs, query, trace)
            try:
                scene = list(parts(obs))
                detail["candidates"] = [p.box for p in scene]
                before = None
                try:
                    src, dst = resolve(scene, kind)
                except PlanningError:
                    plan = future.result()
                    if kind not in ("bell", "stapler") or plan is None:
                        raise
                    src, dst = press_from_image(obs, kind, plan.source), None
                    detail["projected"] = True
                else:
                    if mode == "stream":
                        before = src, dst
                        servo.move(*_move_args(approach(obs, kind, src, dst)))
                    plan = future.result()
                    if plan is not None:
                        src, dst = resolve(scene, kind, plan.source, plan.destination)
                detail.update(source=src.box, destination=dst.box if dst else None,
                              model_valid=plan is not None)
                pose = approach(obs, kind, src, dst)
                if before is None or before[0] is not src or before[1] is not dst:
                    servo.move(*_move_args(pose))
                if not servo.done:
                    finish(obs, servo, kind, src, dst, pose, i)
            except PlanningError as exc:
                detail["rejected"] = str(exc)
            finally:
                future.result()
                detail.update(asdict(trace))
                detail["start_ms"] = (detail.pop("started")-measured.start)*1000
                calls.append(detail)
            if env.steps == detail["at_step"]:
                break
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-measured.start, moves=servo.log, plans=calls,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                motion=measured.measurement,
                first_motion_ms=measured.measurement["ms"] if measured.measurement else None,
                measurement_sha=sha256(Path(motion_eval.__file__).read_bytes()).hexdigest(),
                controller_sha=sha256(Path(__file__).read_bytes()).hexdigest())


def _move_args(pose):
    arm, xyz, yaw = pose
    return arm, xyz, 1., yaw, "approach"


if __name__ == "__main__":
    cv2.setNumThreads(1)
    robotwin._action = action
    run.rollout = rollout
    run.main()
