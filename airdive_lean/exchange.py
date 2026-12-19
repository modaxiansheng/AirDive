"""Exchange objects using an empty support and one button stroke per transfer."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re

import cv2
import numpy as np

from airdive_lean.press import press_once
from airdive_lean.regions import require, view
from airdive_lean.swap import SwapPolicy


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


class ExchangePolicy(SwapPolicy):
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
            obj = current[src]
            # Keep the observed yaw during transport. The cubes can look identical.
            parked = next(i for i in current if i != src)
            target = mats[dst]
            across = math.dist(obj.center, target) > .17
            arm = "left" if (obj.center[0] if across else obj.center[0]+target[0]) < 0 else "right"
            if across:
                # Stay within the opposite arm's reach while keeping the base on the mat.
                target = tuple(float(v) for v in (.96*np.array(target)+.04*np.array(obj.center)))
            yield from self._transfer(obj, replace(obj, center=target), initial.table_z,
                                      clearance=.033 if across else .055, arm=arm)
            supports, moved, cap = inspect(self.observe())
            require(all(math.dist(p, q) < .009 for p, q in zip(mats, supports))
                    and math.dist(button, cap) < .008, "support or button moved")
            require(set(moved) == {dst, parked} and math.dist(moved[dst].center, mats[dst]) < .019
                    and math.dist(moved[parked].center, current[parked].center) < .009,
                    "failed exchange placement check")
            self.record("placed", source=src, destination=dst)
            self.count += 1
            self.contact_motion = True
            yield from press_once(self.observe, self.record, initial.table_z, cap, yaw=90.)
            self.contact_motion = False
            self.record("stroke_complete", transfers=self.count)
            current = moved
