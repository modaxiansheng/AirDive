"""Align loose cubes with a visible straightedge and two closed grippers."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import re

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import Box, Plan, PlanningError
from scripts.dojo_blocks import _blocks


@dataclass(frozen=True)
class Sweep(Plan):
    arms: tuple[str, str]
    start: tuple[tuple[float, float], tuple[float, float]]
    direction: tuple[float, float]
    travel: float
    yaw: float
    depth: float
    clearance: float


def _tools(obs):
    """Fit the long top edge of each shallow rectangular object in metres."""
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    height = cloud[:, :, 2] - obs.table_z
    rows, cols = height.shape
    mask = valid & (height > .0015) & (height < .055)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 60 or x < 1 or y < 1 or x+w >= cols or y+h >= rows:
            continue
        patch = np.s_[y:y+h, x:x+w]
        region = labels[patch] == label
        z = height[patch]
        top = float(np.quantile(z[region], .90))
        face = region & (np.abs(z - top) < .002)
        if top < .003 or face.sum() < max(20, area * .12):
            continue
        points = cloud[patch][face, :2].astype(np.float32)
        if face.sum() < area * .4:
            # A triangular blade can expose its sloped face instead of a broad
            # level top. Require a continuous crest along the entire footprint.
            full = cloud[patch][region, :2].astype(np.float32)
            bounds = cv2.minAreaRect(full)
            narrow, long = sorted(bounds[1])
            if narrow <= .004 or long < 10 * narrow or top > .032:
                continue
            edge = cv2.boxPoints(bounds)
            edges = np.roll(edge, -1, axis=0) - edge
            axis = edges[np.linalg.norm(edges, axis=1).argmax()] / long
            t = (points - bounds[0]) @ axis / long
            if np.min(np.histogram(t, np.linspace(-.5, .5, 9))[0]) < 2:
                continue
            if max(cv2.minAreaRect(points)[1]) < .88 * long:
                continue
            points = full
        rect = cv2.minAreaRect(points)
        width, length = sorted(rect[1])
        if not (.006 <= width <= .075 and .18 <= length <= .85 and length > 5 * width):
            continue
        if cv2.contourArea(cv2.convexHull(points)) < .72 * length * width:
            continue
        corners = cv2.boxPoints(rect)
        sides = np.roll(corners, -1, axis=0) - corners
        axis = sides[np.linalg.norm(sides, axis=1).argmax()].astype(float) / length
        if axis[0] < 0:
            axis *= -1
        box = (int(x * 1000 // cols), int(y * 1000 // rows),
               int(np.ceil((x+w) * 1000 / cols)), int(np.ceil((y+h) * 1000 / rows)))
        yield box, np.asarray(rect[0]), axis, length, width, top


def _sweep(obs, blocks, tool):
    box, centre, axis, length, width, top = tool
    xy = np.asarray([block.xy for block in blocks])
    side = np.median([block.side for block in blocks])
    tangent = (xy - centre) @ axis
    # All objects must fit on the blade and have independent paths.
    if (max(abs(tangent)) + .7 * side > length / 2
            or min(np.diff(sorted(tangent))) < .95 * side):
        return None
    normal = np.array([-axis[1], axis[0]])
    distances = (xy - centre) @ normal
    if np.median(distances) < 0:
        distances *= -1
        normal *= -1
    if min(distances) < (width + side) / 2 - .002:
        return None
    # Back off the trailing edge before descending. Sweep past first contact
    # with the farthest block so that it rotates flush against the blade.
    back = width / 2 + .035
    travel = back + max(distances) - .5 * (width + side) + .9 * side
    if travel > .30:
        return None
    span = .5 * length - min(.055, .16 * length)
    tips = centre - back * normal + np.outer([-span, span], axis)
    ends = tips + travel * normal

    def arm_distances(pair):
        origin = np.array([obs.arms[name].xyz[:2] for name in pair])
        return np.maximum(np.linalg.norm(tips-origin, axis=1),
                          np.linalg.norm(ends-origin, axis=1))

    arms = min(permutations(obs.arms, 2), key=lambda pair: max(arm_distances(pair)))
    if max(arm_distances(arms)) > .52:
        return None
    x0, y0, x1, y1 = zip(*(b.box for b in blocks))
    row: Box = min(x0), min(y0), max(x1), max(y1)
    return Sweep("push", box, row, arms, tuple(map(tuple, tips)), tuple(normal),
                 float(travel), float(np.arctan2(axis[1], axis[0])),
                 obs.table_z + float(np.clip(.55 * top, .003, .014)),
                 obs.table_z + max(.095, top + .06, max(b.height for b in blocks) + .04))


def align_plan(obs, history):
    """Choose a feasible tool sweep from language, calibrated RGB-D and proprioception."""
    text = obs.instruction.lower()
    if not (re.search(r"\b(?:set[ -]square|straight[ -]?edge|ruler)\b", text)
            and re.search(r"\b(?:push|slide|align)\b", text)
            and re.search(r"\b(?:three|3) (?:blocks|cubes)\b", text)
            and re.search(r"\b(?:row|line|straight|align)\b", text)):
        return None
    # The main controller owns the return home. Avoid a second blind push
    # after a completed sweep when the grippers move out of the way.
    if any('"push"' in item and "failed:" not in item for item in history):
        raise PlanningError("straightedge sweep completed, return home")
    if len(obs.arms) != 2:
        return None
    try:
        blocks = list(_blocks(obs))
        if len(blocks) != 3:
            return None
        if max(b.side for b in blocks) > 1.35 * min(b.side for b in blocks):
            return None
        plans = [plan for tool in _tools(obs) if (plan := _sweep(obs, blocks, tool))]
    except (PlanningError, np.linalg.LinAlgError):
        return None
    return plans[0] if len(plans) == 1 else None


def approach(servo, obs, plan):
    """Stage both tools above the free side of the straightedge."""
    for arm, xy in zip(plan.arms, plan.start):
        state = servo.env.proprio()[arm]
        if state.xyz[2] < plan.clearance - .02:
            servo.move(arm, np.r_[state.xyz[:2], plan.clearance], 0., plan.yaw, "clear")
        servo.move(arm, np.r_[xy, plan.clearance], 0., plan.yaw, "approach", tolerance=.006)
    return np.array(plan.start)


def finish(servo, obs, plan, approach):
    """Interleave short strokes so both ends advance within a small angular error."""
    normal = np.asarray(plan.direction)
    for arm, xy in zip(plan.arms, approach):
        servo.move(arm, np.r_[xy, plan.depth], 0., plan.yaw, "lower", tolerance=.0025)
    # Keep the maximum angular offset between supports below two degrees.
    span = np.linalg.norm(approach[0] - approach[1])
    count = int(np.ceil(plan.travel / min(.009, span * .032)))
    for distance in np.linspace(0., plan.travel, count + 1)[1:]:
        for arm, xy in zip(plan.arms, approach):
            if servo.done:
                return
            target = np.r_[xy + distance * normal, plan.depth]
            servo.move(arm, target, 0., plan.yaw, "push", tolerance=.003, limit=3)
            actual = servo.env.proprio()[arm].xyz
            if np.linalg.norm(actual[:2] - target[:2]) > .012:
                raise PlanningError("one side of the straightedge lost contact")
    for arm, xy in zip(plan.arms, approach):
        exit_xy = xy + (plan.travel - .024) * normal
        servo.move(arm, np.r_[exit_xy, plan.depth], 0., plan.yaw, "backoff")
        servo.move(arm, np.r_[exit_xy, plan.clearance], 0., plan.yaw, "retract")
