"""Fallback for raised plates, large bowls and differently finished cooktops."""
import cv2
import numpy as np

from airdive_v3 import bowls as base
from airdive_v3 import view
from airdive_v3.fixtures import _scene


def _rings(xyz, mask, limits, tolerance):
    for ix in base._components(mask, minimum=60, grow=7):
        cloud = xyz[ix]
        if len(cloud) < 28:
            continue
        xy, radius = base._circle(cloud[:, :2])
        if not limits[0] < radius < limits[1]:
            continue
        error = np.abs(np.linalg.norm(cloud[:, :2]-xy, axis=1)-radius)
        if np.median(error) < tolerance and np.ptp(cloud[:, 2]) < .02:
            yield np.r_[xy, np.quantile(cloud[:, 2], .95)], radius


def _augment(scene, obs, target):
    xyz, (r, g, b) = _scene(obs)
    z = xyz[..., 2]
    up = np.array([0., 0., obs.table_z])
    widths = {}
    trim = (r-b > 23) & (g-b > 20) & (abs(r-g) < 5) & (z > .03)
    for pos, radius in _rings(xyz, trim, (.07, .10), .0025):
        center = pos + up
        scene["bowl"].append(center)
        widths[tuple(center)] = radius
    if not scene["plate"]:
        stripe = (r-g > 25) & (r > 90) & (z > .008) & (z < .30)
        for pos, _ in _rings(xyz, stripe, (.05, .075), .007):
            scene["plate"].append(pos + up)
    if not scene["cookie"]:
        # A low rectangular packet can be identified without the wrapper hue.
        for ix in base._components((z > .010) & (z < .034), minimum=80):
            cloud = xyz[ix]
            hull = cv2.convexHull(cloud[:, :2].astype(np.float32))
            center, sides, _ = cv2.minAreaRect(hull)
            short, long = sorted(sides)
            if (.04 < short < .075 and .068 < long < .11 and long > 1.18*short
                    and cv2.contourArea(hull) > .90*short*long
                    and np.std(cloud[:, 2]) < .003):
                scene["cookie"].append(np.r_[center, np.median(cloud[:, 2])] + up)
    if target == "stove":
        # The outer cooktop is a broad flat surface. Its coating may differ
        # from the burner, which can be confused with a dark bowl interior.
        for ix in base._components((z > .021) & (z < .036), minimum=200, grow=2):
            lo, hi = np.quantile(xyz[ix], [.01, .99], axis=0)
            if np.all((hi-lo)[:2] > .15) and np.all((hi-lo)[:2] < .24):
                scene["stove"] = [np.r_[(lo[:2]+hi[:2])/2, hi[2]+obs.table_z]]
                break
    return widths


def handle(obs, servo, instruction):
    env = getattr(servo, "env", None)
    before = getattr(env, "steps", None)
    if base.handle(obs, servo, instruction):
        return True
    parsed = base._parse(instruction.replace("top of the drawer", "top of the cabinet"))
    if not parsed or before is None or servo.done or env.steps != before:
        return False
    source, target = parsed
    top = view.overhead(env, obs)
    scene = base.locate(top)
    widths = _augment(scene, top, target)
    if target == "cabinet" and not scene[target]:
        from .fixtures import _cabinet
        cabinet = _cabinet(_scene(obs)[0])
        if cabinet is not None:
            scene[target] = [cabinet[0] + [0., 0., obs.table_z]]
    src = base._select(scene, source, obs.table_z)
    if src is None or not scene[target]:
        return False
    dst = scene[target][0]
    side = -1 if src[1] > 0 else 1
    if tuple(src) in widths and target == "plate":
        side = -1 if dst[1] > 0 else 1
    yaw = 0.
    if "drawer" in source or src[0]-obs.arms["right"].xyz[0] > .30:
        yaw, side = np.pi/2, 1
    # Extend the standard rim pinch to larger radii. Preserve the horizontal
    # offset at release and leave clearance for the deeper vessel.
    extra = widths.get(tuple(src), .055)-.055
    shift = side*extra*np.array([-np.sin(yaw), np.cos(yaw), 0.])
    base.transfer(servo, src+shift, dst+shift+[0, 0, extra], side=side, yaw=yaw)
    return True
