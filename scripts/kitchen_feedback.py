"""Kitchen trials with contact feedback and wider RGB-D source recovery."""
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from airdive.planner import PlanningError
from airdive_casa import adapter
from airdive_kitchen import evaluate, policy, sensor
from scripts import kitchen_retry as prior


def fingerprint():
    # prior.fingerprint already includes the original evaluation and policy tree.
    return sha256(bytes.fromhex(prior.fingerprint()) + b"scripts/kitchen_feedback.py\0"
                  + Path(__file__).read_bytes()).hexdigest()


def slide(servo, frame, base, basis, text, future, detail):
    """Continue only while the measured hand still tracks the push."""
    move = servo.move

    def follow(arm, xyz, opening, yaw, phase, **kwargs):
        if phase == "withdraw" and not servo.done:
            # The calibrated counter edge can overhang the closed fascia.
            # The parent controller's tilted wrist is still active here.
            last = servo.log[-1]
            direction = basis[:, 0]
            advances = []
            for _ in range(5):
                if servo.done or last["error_m"] > .018:
                    break
                observed = np.asarray(last["actual"])
                requested = observed + .016 * direction
                move(arm, requested, opening, yaw, "seat drawer",
                     dwell=5, tolerance=.004, limit=10)
                last = servo.log[-1]
                last["pitch"] = detail["pitch"]
                progress = float((np.asarray(last["actual"])-observed) @ direction)
                advances.append(progress)
                if progress < .004:
                    break
            detail["extra_advances_m"] = advances
        if not servo.done:
            move(arm, xyz, opening, yaw, phase, **kwargs)

    with patch.object(servo, "move", follow):
        prior.execute(servo, "slide", frame, base, basis, text, future, detail)


def cover(servo, frame, base, basis, text, future, detail):
    """Suppress moving wrist points from a second view's rim estimate."""
    jar = prior.jar

    def locate(view, cloud, space, src, broad=False):
        result = jar(view, cloud, space, src, broad)
        if result is None or not broad:
            return result
        center, height, count = result
        fixed = np.abs(frame.depth-view.depth) < .004
        x, _, z = cloud.transpose(2, 0, 1)
        near = np.linalg.norm(cloud[..., :2]-center, axis=2) < .14
        mask = space & near & fixed & (x > center[0]-.075) & (z > .30) & (z < .54)
        if mask.sum() >= 10:
            detail["static_rim_pixels"] = int(mask.sum())
            height = float(np.quantile(z[mask], .98))
        return center, height, count

    with patch.object(prior, "jar", locate):
        prior.execute(servo, "cover", frame, base, basis, text, future, detail)


def wide_view(env):
    default = sensor.viewpoint

    def wider(env, obs):
        base, basis, point, direction, _, _ = default(env, obs)
        return base, basis, point, direction, -87., 1.85

    with patch.object(sensor, "viewpoint", wider):
        return sensor.observe(env, env.observe(), width=512, rows=400)[0]


def candidates(view, cloud, ice):
    """Only compact, low objects with consistent colour can bypass the model."""
    x, y, z = cloud.transpose(2, 0, 1)
    area = (x > .11) & (np.hypot(x, y) < .85) & (z > .004) & (z < .125)
    red, green, blue = view.rgb.astype(float).transpose(2, 0, 1)
    if ice:
        color = (blue-red > 14) & (blue > green) & (blue > 80)
    else:
        color = (red > 75) & (red > green*1.06) & (green > blue*1.08) & (red-blue > 26)
    for support, matched in ((area & color, True), (area, False)):
        objects = [r for r in policy.regions(view, cloud, support)
                   if .021 < r.sides[0] < .097 and r.sides[1] < .12
                   and r.sides[1] < 1.60*r.sides[0]
                   and .016 < r.height < min(.113, 1.55*r.sides[0])]
        if objects:
            return objects, matched
    return [], False


def project(region, frame, base, basis):
    point = base + basis @ np.r_[region.xy, region.height]
    local = frame.T[:3, :3].T @ (point-frame.T[:3, 3])
    pixel = frame.K @ local
    return 1000*pixel[:2]/pixel[2]/frame.depth.shape[::-1]


def source(servo, frame, cloud, base, basis, ice, future, detail):
    objects, matched = candidates(frame, cloud, ice)
    if not matched:
        wider = wide_view(servo.env)
        expanded, found = candidates(wider, prior.scene(wider, base, basis)[0], ice)
        detail["wide_view"] = True
        if found or not objects:
            objects, matched = expanded, found
            for region in objects:
                region.uv = project(region, frame, base, basis)
    detail.update(candidates=[r.xy.tolist() for r in objects], color_match=matched)
    if len(objects) == 1 and matched:
        return objects[0]
    box = future.result()
    chosen = policy.choose(objects, box)
    if not matched and (box is None or
                        np.linalg.norm(chosen.uv-np.reshape(box, (2, 2)).mean(0)) > 90):
        raise PlanningError("No compact counter object near the grounded box")
    return chosen


def deposit(servo, frame, base, basis, text, future, detail):
    ice = "ice cube" in text.lower()
    if not ice and not any(w in text.lower() for w in ("tangerine", "orange", "mandarin")):
        return prior.execute(servo, "deposit", frame, base, basis, text, future, detail)
    cloud, space = prior.scene(frame, base, basis)
    z = cloud[..., 2]
    if ice:
        # Preserve the original direct pickup for an unambiguous, reachable cube.
        nearby = [r for r in policy.regions(frame, cloud, space & (z>.005) & (z<.21))
                  if .017 < r.sides[0] < .081 and r.sides[1] < 1.35*r.sides[0]
                  and r.height > .012 and r.color[2]-r.color[0] > 15]
        if len(nearby) == 1 and np.linalg.norm(nearby[0].xy) < .61:
            return prior.execute(servo, "deposit", frame, base, basis, text, future, detail)
    sinks = [r for r in policy.regions(frame, cloud, space & (z<-.042) & (z>-.30))
             if r.sides[0] > .112 and r.sides[1] > .22]
    if not sinks:
        raise PlanningError("No visible sink")
    target = max(sinks, key=lambda r: len(r.points)).xy
    src = source(servo, frame, cloud, base, basis, ice, future, detail)
    xy = src.xy
    radius = np.linalg.norm(xy)
    radial = xy / radius
    axis = basis @ [-radial[1], radial[0], 0.]
    forward = np.arctan2(basis[1, 0], basis[0, 0])
    pitch = float(np.clip((radius-.55)*4., 0., 1.09))
    yaw = forward + (np.arctan2(radial[1], radial[0]) if pitch else src.angle-np.pi/2)
    h = float(np.clip(src.height*.51, .014, .06))
    detail.update(receivers=len(sinks), grasp=xy.tolist(), target=target.tolist(),
                  release=.083, reach_m=float(radius), pitch=pitch, pitch_axis=axis.tolist())

    def move(point, height, phase, grip=1., tilt=0., dwell=0, tol=.006):
        if servo.done:
            return
        action = partial(prior.tilted_action, axis=axis, pitch=tilt) if tilt else prior._action
        with patch.object(adapter, "action", action):
            servo.move("right", base + basis @ np.r_[point, height], grip, yaw, phase,
                       dwell=dwell, tolerance=tol, limit=55)
        if tilt:
            servo.log[-1]["pitch"] = tilt

    move(radial*min(radius, .46), .202, "approach")
    future.result()
    move(xy-radial*.056*np.tan(pitch), h+.056, "align", tilt=pitch, tol=.004)
    move(xy, h, "lower", tilt=pitch, tol=.002)
    if servo.done:
        return
    if servo.log[-1]["error_m"] > .022:
        raise PlanningError("Object outside stable grasp reach")
    move(xy, h, "grasp", 0., pitch, 14)
    move(xy-radial*.048*np.sin(pitch), h+.073, "verify", 0., pitch)
    if servo.done:
        return
    if servo.env.proprio()["right"].opening < .055:
        raise PlanningError("Empty pinch after lift")
    move(radial*min(radius, .55), .194, "lift", 0., pitch*.5)
    passage = min(.36, target[0], xy[0])
    move([passage, (radial*min(radius, .46))[1]], .211, "clear tap", 0.)
    move([passage, target[1]], .211, "cross sink", 0.)
    move(target, .205, "transport", 0.)
    move(target, .083, "place", 0.)
    move(target, .083, "release", dwell=12)
    move(target, .18, "retract")
    move(target + [-.095, .15*np.sign(xy[1]-target[1])], .20, "clear receiver")


def execute(servo, op, frame, base, basis, text, future, detail):
    if op not in ("slide", "cover", "deposit"):
        raise PlanningError("Unsupported kitchen operation")
    route = {"slide": slide, "cover": cover, "deposit": deposit}[op]
    route(servo, frame, base, basis, text, future, detail)


def main():
    with patch.object(evaluate.original, "rollout", evaluate.rollout), \
            patch.object(evaluate.original, "fingerprint", fingerprint), \
            patch.object(policy, "execute", execute), patch.object(policy, "parse", prior.parse):
        evaluate.original.main()


if __name__ == "__main__":
    main()
