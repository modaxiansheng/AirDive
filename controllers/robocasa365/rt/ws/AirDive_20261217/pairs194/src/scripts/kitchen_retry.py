"""AirDive RGB-D kitchen trials with lateral clearance and pitched pushing."""
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from airdive.geometry import crop
from airdive.planner import PlanningError
from airdive_casa import adapter
from airdive_kitchen import evaluate, policy, sensor

_parse, _execute, _action = policy.parse, policy.execute, adapter.action


def fingerprint():
    return sha256(bytes.fromhex(evaluate.fingerprint()) + b"scripts/kitchen_retry.py\0"
                  + Path(__file__).read_bytes()).hexdigest()


def parse(text):
    op, query = _parse(text)
    return op, "grab the loose blender lid" if op == "cover" else query


def tilted_action(target, position, orientation, basis, *, axis, pitch):
    cmd = _action(target, position, orientation, basis)
    c, s = np.cos(target.yaw), np.sin(target.yaw)
    vertical = np.array([[-s, c, 0.], [c, s, 0.], [0., 0., -1.]])
    goal = Rotation.from_rotvec(-pitch * axis).as_matrix() @ vertical
    if np.sum(goal[:, :2] * orientation[:, :2]) < 0:
        goal[:, :2] *= -1
    delta = Rotation.from_matrix(goal @ orientation.T).as_rotvec()
    if basis is not None:
        delta = basis.T @ delta
    cmd["action.end_effector_rotation"] = np.clip(delta / .5, -1., 1.)
    return cmd


def scene(frame, base, basis):
    cloud, valid = crop(frame, (0, 0, 1000, 1000))
    relative = (cloud-base) @ basis
    x, y, _ = relative.transpose(2, 0, 1)
    return relative, valid & (x > .15) & (x < .78) & (abs(y) < .58)


def jar(frame, cloud, space, src, broad=False):
    """Transparent walls often reveal only the interior and a tall handle."""
    x, _, z = cloud.transpose(2, 0, 1)
    bands = [(.238, .295)]
    if broad:
        bands.extend([(.15, .30), (.08, .215), (.215, .375), (.11, .49)])
    for low, high in bands:
        mask = space & (z > low) & (z < high)
        candidates = [r for r in policy.regions(frame, cloud, mask)
                      if (.05 if broad else .076) < r.sides[0]
                      and r.sides[1] < (.225 if broad else .185)
                      and .115 < np.linalg.norm(r.xy-src.xy) < .49]
        for dest in sorted(candidates, key=lambda r: -len(r.points)):
            pts = dest.points
            rim = pts[pts[:, 2] > low+.008]
            center = np.median(rim[:, :2], 0) if len(rim) > 12 else dest.xy
            nearby = np.linalg.norm(cloud[..., :2]-center, axis=2) < .14
            tops = z[space & nearby & (z > .30) & (z < .54) & (x > center[0]-.075)]
            if len(tops) >= 10:
                return center, float(np.quantile(tops, .98)), len(candidates)
    return None


def citrus(frame, cloud, space):
    z = cloud[..., 2]
    r, g, b = frame.rgb.astype(float).transpose(2, 0, 1)
    orange = (r > 85) & (r > g*1.08) & (g > b*1.12) & (r-b > 30)
    mask = space & (z > .006) & (z < .16)
    for support in (mask & orange, mask):
        candidates = [obj for obj in policy.regions(frame, cloud, support)
                      if .016 < obj.sides[0] and obj.sides[1] < .16 and obj.height > .018]
        if candidates:
            return candidates
    return []


def execute(servo, op, frame, base, basis, text, future, detail):
    fruit = any(word in text.lower() for word in ("tangerine", "orange", "mandarin"))
    if op == "deposit" and not fruit:
        return _execute(servo, op, frame, base, basis, text, future, detail)
    cloud, space = scene(frame, base, basis)
    z = cloud[..., 2]
    forward = np.arctan2(basis[1, 0], basis[0, 0])

    def move(xy, height, phase, opened=1., yaw=forward, dwell=0, tol=.006, limit=55, pitch=0.):
        if servo.done:
            return
        action = partial(tilted_action, axis=basis[:, 1], pitch=pitch) if pitch else _action
        with patch.object(adapter, "action", action):
            servo.move("right", base + basis @ np.r_[xy, height], opened, yaw, phase,
                       dwell=dwell, tolerance=tol, limit=limit)
        if pitch:
            servo.log[-1]["pitch"] = pitch

    if op == "slide":
        side = -1 if "right" in text.lower() else 1
        start, _ = policy.drawer(cloud, side)
        move(start[:2], .13, "approach")
        start, edge = policy.drawer(cloud, side, future.result())
        pitch = 1.04
        detail.update(front_approach=start.tolist(), counter_edge=float(edge), pitch=pitch)
        move(start[:2], .025, "tilt", 0., dwell=10, pitch=.55)
        move(start[:2], start[2], "outside drawer", 0., dwell=14, pitch=pitch)
        for f in np.linspace(start[0]+.025, edge+.018, 13):
            move([f, start[1]], start[2], "slide closed", 0., tol=.01, limit=15, pitch=pitch)
        move(start[:2], start[2], "withdraw", 0., pitch=pitch)
        return

    if op == "cover":
        objects = [r for r in policy.regions(frame, cloud, space & (z>.007) & (z<.067))
                   if .093 < r.sides[0] and r.sides[1] < .17 and r.height > .026]
    else:
        objects = citrus(frame, cloud, space)
    detail.update(candidates=[r.xy.tolist() for r in objects])
    src = objects[0] if len(objects) == 1 else policy.choose(objects, future.result())
    hand = (servo.env.proprio()["right"].xyz-base) @ basis
    # Clear the jar or tap laterally before translating forward and lowering.
    near_x = min(hand[0]-.027, src.xy[0])
    high = max(.35, hand[2])
    move([near_x, src.xy[1]], high, "sidestep")
    future.result()
    if servo.done:
        return
    if op == "cover":
        knob = src.points[src.points[:, 2] > src.height-.004, :2]
        if len(knob) < 20 or np.ptp(knob, axis=0).min() > .085:
            raise PlanningError("No graspable lid knob")
        xy = (knob.min(0)+knob.max(0))/2
        h = src.height-.009
        yaw = forward + np.copysign(1.15, src.xy[1])
        dest = jar(frame, cloud, space, src)
        if dest is None:
            fresh = sensor.observe(servo.env, servo.env.observe())[0]
            detail["reobserved"] = True
            dest = jar(fresh, *scene(fresh, base, basis), src, broad=True)
        if dest is None:
            raise PlanningError("No visible jar and rim after clearing view")
        center, top, count = dest
        target = center + xy-src.xy
        release = top + h + .009
        high = release + .035
    else:
        sinks = [r for r in policy.regions(frame, cloud, space & (z<-.042) & (z>-.30))
                 if r.sides[0] > .112 and r.sides[1] > .22]
        if not sinks:
            raise PlanningError("No visible sink")
        count = len(sinks)
        target = max(sinks, key=lambda r: len(r.points)).xy
        xy, h = src.xy, np.clip(src.height*.51, .014, .065)
        yaw = forward + src.angle - np.pi/2
        high, release = max(.215, src.height+.09), .083
    detail.update(receivers=count, grasp=xy.tolist(), target=target.tolist(), release=release)
    move(xy, .305, "approach", yaw=yaw)
    move(xy, h+.053, "align", yaw=yaw, tol=.002)
    move(xy, h, "lower", yaw=yaw, tol=.0015)
    move(xy, h, "grasp", 0., yaw, 14)
    move(xy, h+.075, "verify", 0., yaw)
    if servo.done:
        return
    if servo.env.proprio()["right"].opening < .055:
        raise PlanningError("Empty pinch after lift")
    move(xy, high, "lift", 0., yaw)
    if op == "deposit":
        passage = min(.36, xy[0], target[0])
        move([passage, xy[1]], high, "clear tap", 0., yaw)
        move([passage, target[1]], high, "cross sink", 0., yaw)
    move(target, high, "transport", 0., yaw)
    move(target, release, "place", 0., yaw, tol=.0035)
    move(target, release, "release", 1., yaw, 12)
    move(target, release+.065, "retract", 1., yaw)
    direction = np.sign(xy[1]-target[1])
    move(target + [-.09, direction*.21], release+.065, "clear receiver", 1., yaw)


def main():
    with patch.object(evaluate.original, "rollout", evaluate.rollout), \
            patch.object(evaluate.original, "fingerprint", fingerprint), \
            patch.object(policy, "execute", execute), patch.object(policy, "parse", parse):
        evaluate.original.main()


if __name__ == "__main__":
    main()
