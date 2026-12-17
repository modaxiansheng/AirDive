"""Opt-in RoboDojo experiment using only RGB-D, robot state and instructions."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from airdive import control, qwen
from airdive.geometry import Contact, _component, contact, crop, choose_arm
from airdive.planner import PlanningError
from scripts import dojo_eval, dojo_language, motion_eval


def _surface(obs, box, compact=False):
    cloud, valid = crop(obs.camera, box)
    h = cloud[..., 2] - obs.table_z
    keep = valid & (h > .004) & (h < .35)
    # The visible jaws can occlude an object inside the same image box.
    for state in obs.arms.values():
        near = np.sum((cloud[..., :2] - state.xyz[:2]) ** 2, axis=2) < .122 ** 2
        keep &= ~(near & (cloud[..., 2] > state.xyz[2] - .031))
    if compact:
        keep &= h < .125
    return cloud[_component(keep)]


def pinch(obs, box, block=False):
    pts = _surface(obs, box, block)
    if len(pts) < 9:
        raise PlanningError("too few visible tabletop samples")
    top = float(np.quantile(pts[:, 2], .978))
    upper = pts[pts[:, 2] > top - (.003 if block else .008), :2]
    if len(upper) < 6:
        upper = pts[:, :2]
    if block:
        (x, y), (w, h), angle = cv2.minAreaRect(upper.astype('float32'))
        yaw = np.deg2rad((angle + 45) % 90 - 45)
        return Contact(np.array([x, y, obs.table_z + max(.011, (top-obs.table_z)*.46)]),
                       top, float(yaw), min(w, h))
    # Search along the long axis for the central, narrow portion of a handle.
    cloud = pts[:, :2]
    _, axes = np.linalg.eigh(np.cov(cloud.T))
    uv = cloud @ axes
    low, high = np.quantile(uv, [.025, .975], axis=0)
    if high[1]-low[1] > .085 and high[1]-low[1] > 1.45*(high[0]-low[0]):
        candidates = []
        for ratio in (.50, .42, .58, .34, .66):
            at = low[1] + ratio * (high[1]-low[1])
            mask = abs(uv[:, 1]-at) < .012
            if mask.sum() < 18:
                continue
            ends = np.quantile(uv[mask, 0], [.045, .955])
            width = ends[1] - ends[0]
            if .005 <= width < .075:
                height = float(np.quantile(pts[mask, 2], .93))
                candidates.append((width+.04*abs(ratio-.5), at, ends.mean(), width, height))
        if candidates:
            _, at, side, span, height = min(candidates)
            xy = axes @ [side, at]
            yaw = np.arctan2(axes[1, 0], axes[0, 0]) % np.pi - np.pi/2
            return Contact(np.r_[xy, obs.table_z+max(.009,(height-obs.table_z)*.43)],
                           top, float(yaw), float(span))
    # Fall back to the existing gripper for wide and irregular shapes, excluding
    # visible arm pixels from the crop when they obstruct the tabletop.
    baseline = contact(obs, box)
    support = np.linalg.norm(pts[:, :2] - baseline.xyz[:2], axis=1)
    if abs(baseline.top - top) <= .012 and np.any(support < .014):
        return baseline
    _, axes = np.linalg.eigh(np.cov(upper.T))
    lo, hi = np.quantile(upper @ axes, [.02,.98], axis=0)
    xy = axes @ ((lo + hi)/2)
    yaw = np.arctan2(axes[1,0],axes[0,0]) % np.pi - np.pi/2
    return Contact(np.r_[xy,obs.table_z+max(.009,(top-obs.table_z)*.46)],
                   top,float(yaw),float(hi[0]-lo[0]))


class Servo(control.Servo):
    def approach(self, obs, action, src):
        block = self.env.block_plan
        if not block and action != "lift":
            return super().approach(obs, action, src)
        c = pinch(obs, src, block=block)
        arm = choose_arm(obs, c.xyz)
        high = max(c.top+.046, obs.table_z+.117)
        state = self.env.proprio()[arm]
        if state.xyz[2] < high-.035:
            self.move(arm, np.r_[state.xyz[:2],high], 1., c.yaw, "clear")
        self.move(arm, np.r_[c.xyz[:2],high], 1., c.yaw, "approach", tolerance=.013)
        return arm, c, high

    def finish(self, obs, plan, approach):
        arm, c, high = approach
        if plan.action == "lift":
            self.move(arm, c.xyz, 1., c.yaw, "lower", tolerance=.0035)
            self.move(arm, c.xyz, 0., c.yaw, "grasp", dwell=10)
            self.move(arm, np.r_[c.xyz[:2], c.xyz[2]+.141], 0., c.yaw, "lift")
            return
        if not self.env.block_plan:
            return super().finish(obs, plan, approach)
        target = pinch(obs, plan.destination, block=True)
        if np.linalg.norm(target.xyz[:2]-c.xyz[:2]) < .026:
            raise PlanningError("separate source and support required")
        p = c.xyz
        yaw = c.yaw
        z = max(high, target.top+.065)
        self.move(arm, p, 1., yaw, "lower", tolerance=.0028)
        self.move(arm, p, 0., yaw, "grasp", dwell=10)
        self.move(arm, np.r_[p[:2],z], 0., yaw, "lift", tolerance=.005)
        if self.env.proprio()[arm].opening < .075:
            raise PlanningError("grasp did not retain an object")
        self.move(arm, np.r_[target.xyz[:2],z], 0., yaw, "transport", tolerance=.004)
        height = target.top + p[2] - obs.table_z + .005
        place = np.r_[target.xyz[:2], height]
        self.move(arm, place, 0., yaw, "place", tolerance=.0025)
        self.move(arm, place, 1., yaw, "release", dwell=7, tolerance=.004)
        self.move(arm, np.r_[place[:2],z+.03], 1., yaw, "retract")
        if not self.done:
            # Move the open jaws away for a fresh view of the placement.
            xy = self.env.rest[arm]
            self.move(arm, np.r_[xy[:2],high], 1., 0., "clear", tolerance=.018)


class View:
    def __init__(self, env, obs, model):
        self.env, self.obs, self.model = env, obs, model
        self.rest = {name:a.xyz.copy() for name,a in obs.arms.items()}
        self.block_plan = False

    def __getattr__(self, name):
        return getattr(self.env, name)

    def observe(self):
        self.obs = self.env.observe()
        return self.obs

    def predict(self, rgb, instruction, history, trace, source_ready=None):
        from scripts.dojo_blocks import stack_plan
        plan = stack_plan(self.obs, history)
        self.block_plan = plan is not None
        if plan is None:
            return self.model.predict(rgb, instruction, history, trace, source_ready)
        trace.model = "rgbd-components"
        trace.text = json.dumps([plan.action, plan.source, plan.destination])
        trace.source_ms = trace.total_ms = 1000*(perf_counter()-trace.started)
        if source_ready:
            source_ready(plan.action, plan.source)
        return plan


def rollout(env, obs, planner, *args, **kwargs):
    view = View(env, obs, planner)
    with patch.object(control, "Servo", Servo):
        data = control.rollout(view, obs, view, *args, **kwargs)
    data["motion"] = env.measurement
    data["first_motion_ms"] = env.measurement["ms"] if env.measurement else None
    data["measurement_sha"] = sha256(Path(motion_eval.__file__).read_bytes()).hexdigest()
    sources = ("dojo_adaptive.py", "dojo_blocks.py", "dojo_language.py", "dojo_vlm.py")
    data["controller_sha"] = sha256(b"".join(Path(__file__).with_name(name).read_bytes()
                                            for name in sources)).hexdigest()
    return data


def measured(env, obs, *args, **kwargs):
    tracked = motion_eval.Measured(env, obs.arms)
    return rollout(tracked, obs, *args, **kwargs)


def main(argv=None):
    with patch.object(qwen, 'roles', dojo_language.roles), patch.object(motion_eval, 'rollout', measured):
        return dojo_eval.main(argv)


if __name__ == "__main__":
    main()
