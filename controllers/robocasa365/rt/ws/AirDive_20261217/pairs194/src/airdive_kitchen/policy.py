"""Robot-relative geometric proposals and feedback for a kitchen RGB-D sensor."""
from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import PlanningError


def parse(instruction):
    text = " ".join(instruction.lower().strip(". ").split())
    if "drawer" in text and "close" in text:
        return "slide", "grab the open drawer front"
    if "blender" in text and "lid" in text:
        return "cover", "grab the loose blender lid lying on the counter"
    if "sink" in text:
        item = re.sub(r"^(pick up|pick|put|place|move) ", "", text)
        item = re.split(r" from | and | in | into ", item)[0]
        return "deposit", "grab " + item
    raise PlanningError("Unsupported kitchen operation")


@dataclass
class Region:
    xy: np.ndarray
    sides: np.ndarray
    angle: float
    height: float
    uv: np.ndarray
    points: np.ndarray
    color: np.ndarray


def regions(frame, points, mask):
    count, labels, stats, uv = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, count):
        if stats[i, 4] < 35:
            continue
        use = labels == i
        p = points[use]
        center, size, angle = cv2.minAreaRect(np.ascontiguousarray(p[:, :2], dtype=np.float32))
        angle = np.deg2rad(angle) + (np.pi/2 if size[0] > size[1] else 0.)
        yield Region(np.array(center), np.sort(size), angle, np.quantile(p[:, 2], .99),
                     uv[i]*1000/frame.depth.shape[::-1], p, np.median(frame.rgb[use], axis=0))


def choose(candidates, box):
    if not candidates:
        raise PlanningError("No visible source above the counter")
    if box is None:
        if len(candidates) != 1:
            raise PlanningError("Ambiguous objects without a grounded model response")
        return candidates[0]
    center = np.mean(np.reshape(box, (2, 2)), axis=0)
    return min(candidates, key=lambda p: np.linalg.norm(p.uv-center))


def drawer(points, side, hint=None):
    """Fit a protruding fascia and the recessed counter edge in the arm frame."""
    x, y, z = points.transpose(2, 0, 1)
    lateral = y*side
    band = (lateral > .15) & (lateral < .75)
    panel = band & (z > -.22) & (z < -.055) & (x > -.25) & (x < .25)
    if panel.sum() < 120:
        raise PlanningError("No broad drawer face")
    bins, counts = np.unique(np.rint(x[panel]/.006), return_counts=True)
    front = np.median(x[panel & (abs(x-bins[np.argmax(counts)]*.006)<.009)])
    face = panel & (abs(x-front)<.012)
    lower, upper = np.quantile(lateral[face], [.01,.99])
    if upper - lower < .15:
        raise PlanningError("Drawer face too narrow")
    # Touch the nearer half, clear of the projecting handle.
    center = lower + min(.17, .32*(upper-lower))
    if hint is not None:
        u, v = np.mean(np.reshape(hint, (2, 2)), axis=0)/1000
        row, col = np.rint([v, u]*(np.asarray(face.shape)-1)).astype(int)
        if face[row, col]:
            center = np.clip(lateral[row, col], lower+.1, center+.025)
    top = band & (abs(z)<.014) & (x > front+.05) & (x < .75)
    if top.sum() < 50:
        raise PlanningError("No visible counter behind drawer")
    edge = np.quantile(x[top], .02)
    height = np.clip(np.quantile(z[face], .93)-.048, -.155, -.084)
    return np.array([front-.079, side*center, height]), edge


def execute(servo, op, frame, base, basis, text, future, detail):
    cloud, valid = crop(frame, (0, 0, 1000, 1000))
    relative = (cloud-base) @ basis
    x, y, z = relative.transpose(2, 0, 1)
    space = valid & (x>.15) & (x<.78) & (abs(y)<.58)
    forward = np.arctan2(basis[1, 0], basis[0, 0])

    def move(xy, height, phase, opened=1., yaw=forward, dwell=0, tol=.006):
        if not servo.done:
            servo.move("right", base + basis @ np.r_[xy, height], opened, yaw, phase,
                       dwell=dwell, tolerance=tol, limit=55)

    if op == "slide":
        side = -1 if "right" in text.lower() else 1
        start, edge = drawer(relative, side)
        move(start[:2], .13, "approach")
        start, edge = drawer(relative, side, future.result())
        move(start[:2], start[2], "outside drawer", 0.)
        for f in np.linspace(start[0]+.025, edge-.006, 12):
            move([f, start[1]], start[2], "slide closed", 0., tol=.012)
        move(start[:2], start[2], "withdraw", 0.)
        return

    if op == "cover":
        objects = [r for r in regions(frame, relative, space & (z>.007) & (z<.067))
                   if .093 < r.sides[0] and r.sides[1] < .17 and r.height > .026]
        vessels = [r for r in regions(frame, relative, space & (z>.238) & (z<.295))
                   if .076 < r.sides[0] and r.sides[1] < .185]
    else:
        objects = [r for r in regions(frame, relative, space & (z>.005) & (z<.21))
                   if .017 < r.sides[0] < .081 and r.sides[1]<.165 and r.height>.012]
        vessels = [r for r in regions(frame, relative, space & (z<-.042) & (z>-.30))
                   if r.sides[0]>.112 and r.sides[1]>.22]
    detail.update(candidates=[p.xy.tolist() for p in objects], receivers=len(vessels))
    if not vessels:
        raise PlanningError("No visible receiving surface")
    dest = max(vessels, key=lambda r: len(r.points))
    preview = objects
    if "ice cube" in text.lower():
        preview = [p for p in objects if p.color[2]-p.color[0]>15 and p.sides[1]<1.35*p.sides[0]]
    if len(preview) == 1:
        item = preview[0]
        move(item.xy, .195, "approach")
    src = choose(preview or objects, future.result())
    if len(preview) != 1 or item is not src:
        move(src.xy, .195, "approach")
    if op == "cover":
        # Grip the raised knob, not the full width of the surrounding lid.
        knob = src.points[src.points[:, 2] > src.height-.004]
        if len(knob) < 20 or np.ptp(knob[:, :2], axis=0).min() > .085:
            raise PlanningError("No graspable lid knob")
        xy = (knob[:, :2].min(0)+knob[:, :2].max(0))/2
        yaw = forward
        h = src.height-.011
        rim = dest.points[dest.points[:,2]>.246]
        target = np.median(rim[:, :2], axis=0) + xy-src.xy
        # The transparent walls return interior depth. Use the height of the
        # visible handle beside the jar to recover the rim clearance.
        near = np.linalg.norm(relative[..., :2]-target, axis=2)<.14
        tops = z[near & (z>.31) & (z<.54) & (x>target[0]-.075)]
        if len(tops) < 10:
            raise PlanningError("Insufficient visible rim support")
        release = float(np.quantile(tops, .98)) + h + .01
        high = release+.055
    else:
        xy = src.xy
        yaw = forward + src.angle - np.pi/2
        h = np.clip(src.height*.51, .012, .065)
        target, high, release = dest.xy, max(.205, src.height+.09), .083
    detail.update(grasp=xy.tolist(), target=target.tolist(), release=release)
    move(xy, h+.048, "align", yaw=yaw, tol=.0025)
    move(xy, h, "lower", yaw=yaw, tol=.002)
    move(xy, h, "grasp", 0., yaw, 12)
    move(xy, h+.085, "verify", 0., yaw)
    if servo.done:
        return
    if servo.env.proprio()["right"].opening < .055:
        raise PlanningError("Empty pinch after lift")
    move(xy, high, "lift", 0., yaw)
    move(target, high, "transport", 0., yaw)
    move(target, release, "place", 0., yaw, tol=.0035)
    move(target, release, "release", 1., yaw, 12)
    move(target, release+.082, "retract", 1., yaw)
    direction = np.sign(xy[1]-target[1])
    move(target + [-.09, direction*.21], release+.075, "clear receiver", 1., yaw)
