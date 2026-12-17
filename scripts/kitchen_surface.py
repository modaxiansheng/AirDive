"""Ground a panel button in the native RGB-D view and press along its normal."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import numpy as np

from airdive.control import Servo
from airdive.planner import PlanningError, Stream
from airdive_casa import adapter
from airdive_kitchen import evaluate
from scripts import kitchen_feedback as feedback


_slide = feedback.slide


def follow_drawer(servo, frame, base, basis, text, future, detail):
    """Keep seating a drawer while the hand is still travelling freely.

    The first visible counter edge can be a projection in front of the cabinet.
    Follow the original tilted path only after sustained measured progress.
    Leave room for withdrawal and never continue through a blocked contact.
    """
    move = servo.move
    direction = basis[:, 0]

    def extend(arm, xyz, opening, yaw, phase, **kwargs):
        recent = detail.get("extra_advances_m", [])
        if (phase == "withdraw" and not servo.done and len(recent) >= 3
                and min(recent[-3:]) > .006):
            last = servo.log[-1]
            anchor = np.asarray(last["actual"])
            progress = []
            for _ in range(12):
                if (servo.done or last["error_m"] > .018
                        or servo.env.max_steps - servo.env.steps < 46):
                    break
                previous = np.asarray(last["actual"])
                displacement = float((previous - anchor) @ direction)
                if displacement + .016 > .16:
                    break
                goal = anchor + (displacement + .016) * direction
                move(arm, goal, opening, yaw, "follow drawer", dwell=5, limit=10, tolerance=.004)
                last = servo.log[-1]
                last["pitch"] = detail["pitch"]
                advance = float((np.asarray(last["actual"]) - previous) @ direction)
                progress.append(advance)
                if advance < .004:
                    break
            detail["contact_advances_m"] = progress
        if not servo.done:
            move(arm, xyz, opening, yaw, phase, **kwargs)

    with patch.object(servo, "move", extend):
        _slide(servo, frame, base, basis, text, future, detail)


@dataclass
class Button:
    point: np.ndarray
    inward: np.ndarray
    support: int
    residual: float


def button(frame, box):
    """Estimate the panel from nearby pixels, then intersect the button ray.

    A microwave panel can be high above the worktop. Only metric distances
    relative to the observed button enter this fit.
    """
    rows, cols = frame.depth.shape
    x0, y0, x1, y1 = np.asarray(box) * [cols, rows, cols, rows] / 1000
    width, height = x1 - x0, y1 - y0
    if not (2 <= width <= cols * .30 and 2 <= height <= rows * .30):
        raise PlanningError("expected a compact button proposal")
    cx, cy = (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2
    i, j = int(round(cx)), int(round(cy))
    rx, ry = max(7, int(1.75 * width)), max(7, int(1.75 * height))
    ys, xs = np.mgrid[max(0, j-ry):min(rows, j+ry+1), max(0, i-rx):min(cols, i+rx+1)]
    depth = frame.depth[ys, xs]
    valid = np.isfinite(depth) & (depth > 0)
    central = (abs(xs-cx) <= max(1., .23*width)) & (abs(ys-cy) <= max(1., .23*height))
    if (valid & central).sum() < 3:
        raise PlanningError("button centre lacks valid depth")
    d = np.median(depth[valid & central])
    valid &= abs(depth - d) < .11
    if valid.sum() < 32:
        raise PlanningError("insufficient panel support")
    transform = frame.T[:3, :3] @ np.linalg.inv(frame.K)
    origin = frame.T[:3, 3]
    ray = transform @ [cx, cy, 1.]
    pixels = np.stack((xs[valid], ys[valid], np.ones(valid.sum())), axis=1)
    pts = origin + (pixels @ transform.T) * depth[valid, None]

    # Prefer the face around the control. Trim returns from the handle,
    # cabinet or nearby discontinuities before estimating the final normal.
    middle = central[valid]
    subset = pts[np.linalg.norm(pts - (origin + ray*d), axis=1) < .105]
    for cutoff in (.018, .007, .004, None):
        if len(subset) < 30:
            raise PlanningError("too few coplanar points")
        ref = subset.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov((subset - ref).T))
        normal = vectors[:, 0]
        if cutoff:
            signed = (subset - ref) @ normal
            subset = subset[abs(signed - np.median(signed)) <= cutoff]
    residual = float(np.sqrt(max(0., values[0])))
    if values[1] < .005**2 or residual > .0025:
        raise PlanningError("unreliable panel fit")
    if normal @ ray < 0:
        normal *= -1
    if abs(normal[2]) > .45 or normal @ ray < .35 * np.linalg.norm(ray):
        raise PlanningError("expected a front-facing vertical panel")
    # Use the depth on the cap itself so raised buttons are not overdriven.
    cap = np.median((pts[middle] - ref) @ normal)
    if abs(cap) > .035:
        raise PlanningError("button and fitted panel disagree")
    distance = ((ref-origin) @ normal + cap) / (ray @ normal)
    return Button(origin + ray * distance, normal, len(subset), residual)


def press(servo, target, detail):
    """Advance in short, measured increments and stop at contact or success."""
    normal = target.inward
    yaw = float(np.arctan2(normal[1], normal[0]))
    pitch = float(np.arccos(np.clip(-normal[2], -1., 1.)))
    axis = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    detail.update(point=target.point.tolist(), direction=normal.tolist(), pitch=pitch,
                  panel_points=target.support, residual_m=target.residual)

    def move(offset, phase, *, tilt=pitch, **kwargs):
        goal = target.point + offset * normal
        action = partial(feedback.prior.tilted_action, pitch=tilt, axis=axis)
        with patch.object(adapter, "action", action):
            servo.move("right", goal, 0., yaw, phase, **kwargs)
        servo.log[-1]["pitch"] = tilt
        return np.asarray(servo.log[-1]["actual"])

    move(-.155, "approach panel", tilt=.6*pitch, tolerance=.012, limit=55)
    if servo.done:
        return
    last = move(-.072, "align button", tolerance=.006, limit=42)
    if servo.done:
        return
    error = last - target.point
    if np.linalg.norm(error - normal * (normal @ error)) > .015:
        raise PlanningError("hand off the button approach axis")
    progress = []
    for offset in (-.047, -.027, -.015, -.005, .004, .011):
        actual = move(offset, "press button", dwell=4, tolerance=.003, limit=12)
        advance = float((actual - last) @ normal)
        progress.append(advance)
        last = actual
        if servo.done or advance < .0015:
            break
    detail["advances_m"] = progress
    if not servo.done:
        move(-.115, "withdraw", tolerance=.01)


def rollout(env, obs, planner, mode, max_plans):
    """Keep the existing feedback controller for other supported instructions."""
    if not re.search(r"\b(?:press|push|tap)\b.*\bbutton\b", obs.instruction, re.I):
        return evaluate.rollout(env, obs, planner, mode, max_plans)
    servo = Servo(env, env.start, [])
    detail = dict(at_step=0, instruction=obs.instruction, operation="panel")
    trace = Stream()
    failure = None
    try:
        proposal = planner.predict(obs.camera.rgb, obs.instruction, [], trace)
        if proposal.action != "press":
            raise PlanningError("expected a press proposal")
        detail["model_source"] = proposal.source
        press(servo, button(obs.camera, proposal.source), detail)
    except PlanningError as exc:
        failure = str(exc)
        detail["rejected"] = failure
    detail.update(asdict(trace))
    detail["start_ms"] = 1000 * (detail.pop("started") - env.start)
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps,
                seconds=perf_counter()-env.start,
                first_move_ms=servo.log[0]["start_ms"] if servo.log else None,
                plans=[detail], moves=servo.log, failure=failure, auxiliary_rgbd=False)


def fingerprint():
    sha = sha256(bytes.fromhex(feedback.fingerprint()))
    for name in ("kitchen_surface.py", "cpu_kitchen.py", "audit_rim.py"):
        sha.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes())
    return sha.hexdigest()


def main():
    from scripts.audit_rim import software_renderer
    from scripts.cpu_kitchen import CPUVisual

    if os.environ.get("AIRDIVE_DEVICE") != "cpu":
        raise RuntimeError("Use the offline CPU environment with CUDA hidden")
    software_renderer()
    with patch.object(evaluate.original, "FrozenQwen", CPUVisual), \
            patch.object(evaluate.original, "rollout", rollout), \
            patch.object(evaluate.original, "fingerprint", fingerprint), \
            patch.object(feedback, "slide", follow_drawer), \
            patch.object(evaluate.policy, "execute", feedback.execute), \
            patch.object(evaluate.policy, "parse", feedback.prior.parse):
        evaluate.original.main()


if __name__ == "__main__":
    main()
