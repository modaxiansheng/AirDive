"""Exchange objects using an empty support and one button stroke per transfer."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re

import cv2
import numpy as np

from airdive_lean.press import press_once
from airdive_lean.regions import require, view
from airdive_lean.swap import SwapPolicy, GraspRejected


@dataclass(frozen=True)
class Block:
    center: tuple
    yaw: float
    stem: float
    z: float

    def grasp(self, slot):
        return slot.center


def _components(mask, minimum=50):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    rows, cols = mask.shape
    for i, (x, y, w, h, count) in enumerate(stats[1:], 1):
        if count >= minimum and min(x, y, cols-x-w, rows-y-h) >= 2:
            yield np.nonzero(labels == i)


def _points(u, v, indices):
    return np.stack([u[indices], v[indices]], axis=1).astype(np.float32)


def inspect(obs):
    """Find three thin supports, two square top planes, and a single round cap."""
    x, y, z, fg, rgb = view(obs)
    mats, pieces, buttons = [], [], []
    for ix in _components((z > .002) & (z < .01), 115):
        xy = _points(x, y, ix)
        centre, radius = cv2.minEnclosingCircle(xy)
        if not .026 < radius < .063:
            continue
        edges = np.linalg.norm(xy - centre, axis=1)
        arc = np.arctan2(*(xy[edges > .77*radius]-centre).T)
        if len(np.unique(np.floor((arc+math.pi)*6/math.pi))) >= 10:
            mats.append(centre)
    require(len(mats) == 3, "expected three separate mat rims")
    mats.sort()
    require(min(math.dist(a, b) for a, b in zip(mats, mats[1:])) > .06, "overlapping supports")
    for ix in _components(fg & (z > .012) & (z < .115)):
        top = float(np.quantile(z[ix], .94))
        good = np.abs(z[ix]-top) < .0018
        if np.count_nonzero(good) < max(45, .36*len(good)):
            continue
        points = _points(x, y, ix)[good]
        center, size, yaw = cv2.minAreaRect(points)
        if not .019 < min(size) <= max(size) < .073 or min(size)/max(size) < .83:
            continue
        area = cv2.contourArea(cv2.convexHull(points))
        ratio = area / math.prod(size)
        d = [math.dist(center, m) for m in mats]
        if ratio > .85 and min(d) < .024:
            slot = int(np.argmin(d))
            angle = (yaw + 45.) % 90. - 45.
            pieces.append((slot, Block(center, angle, sum(size)/2., top)))
        elif .62 < ratio < .86 and min(d) > .055:
            centre, _ = cv2.minEnclosingCircle(points)
            buttons.append((*centre, float(obs.table_z)+top))
    require(len(pieces) == 2 and pieces[0][0] != pieces[1][0], "unverified block occupancy")
    require(len(buttons) == 1, "ambiguous button")
    return mats, dict(pieces), buttons[0]


def grasp_axis(block, across, retry):
    """Select one of the two square axes, preferring transverse jaws on long moves.

    A retry uses the other axis of the freshly observed square. The first descent
    on a long traverse leaves extra clearance above the support. Heights are
    fractions of observed top height above the table, independent of layout.
    """
    transverse = bool(across) != bool(retry)
    yaw = block.yaw
    if transverse:
        yaw += 90. if yaw < 0. else -90.
    fraction = .67 if across or retry else .55
    return replace(block, yaw=yaw), fraction


class ExchangePolicy(SwapPolicy):
    def __call__(self, view):
        self.remaining = (view.get("remaining_calls", 112), view.get("remaining_steps", 700))
        return super().__call__(view)

    def _observe_slots(self, mats, button, expected, stable):
        """Read a new scene, including the source after any rejected close."""
        supports, objects, cap = inspect(self.observe())
        require(all(math.dist(p, q) < .009 for p, q in zip(mats, supports))
                and math.dist(button, cap) < .008, "support or button moved")
        require(set(objects) == set(expected), "unexpected mat occupancy")
        for i, block in stable.items():
            require(math.dist(objects[i].center, block.center) < .009, "parked block moved")
        return objects, cap

    def _steps(self):
        initial = self.observe()
        require(re.fullmatch(r"(?:swap|exchange) the two blocks using the empty mat,? "
                             r"(?:pressing|and press) the button after each move\.?",
                             " ".join(initial.instruction.lower().split())), "unsupported exchange")
        mats, current, button = inspect(initial)
        self.record("supports", mats=mats, blocks=list(current), button=button)
        a, b = sorted(current)
        free, = set(range(3))-set(current)
        for src, dst in ((a, free), (b, a), (free, b)):
            parked = next(i for i in current if i != src)
            stable = {parked: current[parked]}
            across = math.dist(mats[src], mats[dst]) > .17
            for attempt in range(2):
                observed = current[src]
                obj, fraction = grasp_axis(observed, across, attempt)
                target = mats[dst]
                arm = "left" if (obj.center[0] if across else obj.center[0]+target[0]) < 0 else "right"
                if across:
                    # An inset along the travel axis keeps the target reachable.
                    target = tuple(float(v) for v in (.96*np.array(target)+.04*np.array(obj.center)))
                self.record("grasp_plan", arm=arm, source=src, destination=dst, attempt=attempt,
                            center=obj.center, yaw=obj.yaw, fraction=fraction)
                try:
                    yield from self._transfer(obj, replace(obj, center=target), initial.table_z,
                                              clearance=.033 if across else .055, arm=arm,
                                              grasp_fraction=fraction)
                    break
                except GraspRejected:
                    # Retrying a lift, release or uncertain button event could
                    # corrupt the sequence. Only retry an already-retracted miss.
                    require(attempt == 0, "repeated grasp rejection")
                    calls, steps = self.remaining
                    require(calls >= 1 + 23*(3-self.count) and steps >= 100*(3-self.count),
                            "insufficient retry budget")
                    current, _ = self._observe_slots(mats, button, current, stable)
                    newer = current[src]
                    require(math.dist(newer.center, observed.center) < .018
                            and abs(newer.stem-observed.stem) < .005, "unreliable regrasp")
                    self.record("regrasp", source=src, before=observed.center, after=newer.center)
            # Never infer a placement from a commanded trajectory or a static image.
            moved, cap = self._observe_slots(mats, button, (dst, parked), stable)
            require(math.dist(moved[dst].center, mats[dst]) < .019, "placement off centre")
            self.record("placed", source=src, destination=dst)
            self.count += 1
            self.contact_motion = True
            yield from press_once(self.observe, self.record, initial.table_z, cap, yaw=90.)
            self.contact_motion = False
            self.record("stroke_complete", transfers=self.count)
            current, _ = self._observe_slots(mats, button, moved, moved)
