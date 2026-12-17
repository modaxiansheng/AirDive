"""Grasp an upright coin and align its edge with a recessed slot in RGB-D."""
from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import Box, Plan, PlanningError


@dataclass(frozen=True)
class Deposit(Plan):
    arm: str
    pinch: tuple[float, float, float]
    rim: tuple[float, float, float]
    coin_yaw: float
    slot_yaw: float
    clearance: float
    diameter: float


@dataclass(frozen=True)
class _Feature:
    box: Box
    point: tuple[float, float, float]
    yaw: float
    length: float
    width: float


def _regions(mask):
    """Local component pixels and a one-pixel ring, excluding clipped contours."""
    rows, cols = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 12 or min(w, h) < 2 or not (0 < x < x+w < cols and 0 < y < y+h < rows):
            continue
        patch = np.s_[y-1:y+h+1, x-1:x+w+1]
        part = labels[patch] == label
        ring = cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~part
        box = (int(x * 1000 // cols), int(y * 1000 // rows),
               int(np.ceil((x+w) * 1000 / cols)), int(np.ceil((y+h) * 1000 / rows)))
        yield patch, part, ring, box


def _axis(xy):
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    axis = vectors[:, 1]
    if axis[0] < 0:
        axis *= -1
    return axis, np.array([-axis[1], axis[0]]), float(np.arctan2(axis[1], axis[0]))


def _coins(cloud, valid, z, table):
    """Look for a thin upright disk with an exposed, rounded upper arc."""
    for patch, part, ring, box in _regions(valid & (z > .0025) & (z < .065)):
        local = z[patch]
        if np.mean(np.abs(local[ring]) < .003) < .75:
            continue
        height = local[part]
        top = float(np.quantile(height, .98))
        upper = height > .48 * top
        if not .014 < top < .055 or upper.sum() < 10 or height.min() > .42 * top:
            continue
        xy = cloud[patch][part, :2]
        axis, normal, yaw = _axis(xy[upper])
        u, v = xy @ axis, xy @ normal
        length = float(np.ptp(u))
        width = float(np.ptp(v[upper]))
        if not (.70 * top < length < 1.38 * top and width < .27 * length
                and np.ptp(v) < .40 * length and np.ptp(u[upper]) > .72 * length):
            continue
        # A rectangular plate or an edge-on wall has a full-width upper edge.
        arc = u[height > .90 * top]
        mid = (u.min() + u.max()) * .5
        if len(arc) < 2 or np.ptp(arc) > .83 * length or abs(np.median(arc)-mid) > .25 * length:
            continue
        centre = mid * axis + np.median(v[upper]) * normal
        pinch = (*centre, table + .62 * top)
        yield _Feature(box, pinch, yaw, max(length, top), width)


def _slots(obs, valid, z):
    """Intersect the recess pixel rays with the lip, avoiding depth inside the bank."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    filled = cv2.morphologyEx(np.where(valid, z, -1.).astype(np.float32),
                              cv2.MORPH_CLOSE, kernel)
    recessed = valid & (filled > .035) & (filled < .24) & (filled-z > .012)
    cam = obs.camera
    rays = (cam.T[:3, :3] @ np.linalg.inv(cam.K)).T
    origin = cam.T[:3, 3]
    for patch, part, ring, box in _regions(recessed):
        border = z[patch][ring]
        if not np.isfinite(border).all() or not valid[patch][ring].all():
            continue
        top = float(np.median(border))
        if not .035 < top < .24 or np.mean(abs(border - top) < .003) < .88:
            continue
        # An aperture must have both a real depth drop and a contrasting interior.
        image = cam.rgb[patch].max(axis=2)
        if (np.median(z[patch][part]) > top - .015
                or np.median(image[part]) > .70 * np.median(image[ring])
                or np.median(image[ring]) < 35):
            continue
        y, x = np.nonzero(part)
        centres = np.column_stack((x + patch[1].start, y + patch[0].start, np.ones(len(x))))
        directions = centres @ rays
        if np.any(directions[:, 2] >= -1e-5):
            continue
        scale = (obs.table_z + top - origin[2]) / directions[:, 2:3]
        if np.any(scale <= 0):
            continue
        xy = origin[:2] + directions[:, :2] * scale
        axis, normal, yaw = _axis(xy)
        u, v = xy @ axis, xy @ normal
        length = float(np.ptp(u))
        width = float(np.ptp(v))
        if not (.014 < length < .085 and .001 < width < .014 and length > 3 * width):
            continue
        if cv2.contourArea(cv2.convexHull(xy.astype(np.float32))) < .52 * length * width:
            continue
        centre = axis * ((u.min()+u.max())*.5) + normal * v.mean()
        rim = (*centre, obs.table_z + top)
        yield _Feature(box, rim, yaw, length, width)


def slot_plan(obs, history):
    """Require an unambiguous coin, matching opening and common working arm."""
    text = obs.instruction.lower()
    if not (re.search(r"\b(?:coin|token)\b", text)
            and re.search(r"\b(?:insert|deposit|drop|put)\b", text)
            and re.search(r"\b(?:bank|slot|piggybank)\b", text)):
        return None
    if any('"pick"' in entry and "failed:" not in entry for entry in history):
        raise PlanningError("deposit completed, return home")
    if not obs.arms:
        return None
    try:
        cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
        z = cloud[..., 2] - obs.table_z
        coins = list(_coins(cloud, valid, z, obs.table_z))
        slots = list(_slots(obs, valid, z))
    except (PlanningError, np.linalg.LinAlgError):
        return None
    if len(coins) != 1 or len(slots) != 1:
        return None
    coin, slot = coins[0], slots[0]
    xy = np.array([coin.point[:2], slot.point[:2]])
    if (not .98 * coin.length <= slot.length < 2.8 * coin.length
            or slot.width < .70 * coin.width or np.linalg.norm(xy[1] - xy[0]) < .065):
        return None

    def extent(name):
        return np.linalg.norm(xy - obs.arms[name].xyz[:2], axis=1).max()

    arm = min(obs.arms, key=extent)
    if extent(arm) > .46:
        return None
    clearance = slot.point[2] + coin.length + .028
    return Deposit("pick", coin.box, slot.box, arm, coin.point, slot.point,
                   coin.yaw, slot.yaw, clearance, coin.length)


def approach(servo, obs, plan):
    """Open the jaw along the coin normal before descending."""
    arm = plan.arm
    state = servo.env.proprio()[arm]
    if state.xyz[2] < plan.clearance - .012:
        servo.move(arm, np.r_[state.xyz[:2], plan.clearance], 1., plan.coin_yaw, "clear")
    above = np.r_[plan.pinch[:2], plan.clearance]
    servo.move(arm, above, 1., plan.coin_yaw, "approach", tolerance=.005)
    return above


def finish(servo, obs, plan, approach):
    """Seat the bottom edge before opening the fingers, then withdraw vertically."""
    arm = plan.arm
    pinch = np.asarray(plan.pinch)
    servo.move(arm, pinch, 1., plan.coin_yaw, "lower", tolerance=.0015)
    if servo.done:
        return
    if np.linalg.norm(servo.env.proprio()[arm].xyz - pinch) > .004:
        raise PlanningError("coin grasp not aligned")
    servo.move(arm, pinch, 0., plan.coin_yaw, "grasp", dwell=10, tolerance=.002)
    servo.move(arm, approach, 0., plan.coin_yaw, "lift", tolerance=.004)
    if servo.done:
        return
    if not .004 < servo.env.proprio()[arm].opening < .20:
        raise PlanningError("thin object not retained")
    above = np.r_[plan.rim[:2], plan.clearance]
    servo.move(arm, above, 0., plan.slot_yaw, "transport", tolerance=.003)
    # Keep the jaw above the lip while the exposed bottom of the coin enters.
    insert = np.asarray(plan.rim) + [0., 0., max(.008, .40 * plan.diameter)]
    servo.move(arm, insert, 0., plan.slot_yaw, "insert", tolerance=.0015)
    if servo.done:
        return
    if np.linalg.norm(servo.env.proprio()[arm].xyz - insert) > .004:
        raise PlanningError("coin did not reach the aperture")
    servo.move(arm, insert, 1., plan.slot_yaw, "release", dwell=8, tolerance=.0025)
    servo.move(arm, above, 1., plan.slot_yaw, "retract", tolerance=.005)
