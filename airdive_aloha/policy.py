"""Top-view RGB-D localization and joint-position skills for two ViperX arms."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from airdive.planner import PlanningError


@dataclass(frozen=True)
class Part:
    xy: np.ndarray
    span: np.ndarray
    uv: np.ndarray


def locate(camera, table_z, color, box=None):
    """Match a visible, saturated component to the referring-expression box."""
    r, g, b = np.moveaxis(camera.rgb.astype(np.int16), -1, 0)
    red = color == "red"
    main, other = (r, b) if red else (b, r)
    mask = (main > 80) & (main - np.maximum(other, g) > 45)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    h, w = camera.depth.shape
    target = np.mean(np.reshape(box, (2, 2)), axis=0) if box is not None else None
    candidates = []
    for i in range(1, n):
        if stats[i, 4] < 10:
            continue
        y, x = np.nonzero(labels == i)
        d = camera.depth[y, x]
        rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(camera.K).T
        xyz = (rays * d[:, None]) @ camera.T[:3, :3].T + camera.T[:3, 3]
        xy = xyz[(xyz[:, 2] > table_z + .003) & (xyz[:, 2] < table_z + .12), :2]
        if len(xy) < 10:
            continue
        low, high = np.min(xy, axis=0), np.max(xy, axis=0)
        span = high - low + np.median(d) / camera.K[0, 0]
        if min(span) < .008 or max(span) > .2:
            continue
        uv = centers[i] * 1000. / [w, h]
        distance = np.linalg.norm(uv - target) if target is not None else -len(xy)
        if target is None or distance <= 150:
            candidates.append((distance, Part((low + high)/2, span, uv)))
    if not candidates:
        raise PlanningError(f"No matching {color} RGB-D component")
    return min(candidates, key=lambda pair: pair[0])[1]


def joints(arm, xyz, opening, *, side=False):
    """Solve the vertical shoulder/elbow plane for the robot's calibration site.

    Dimensions and joint bounds are from the two ViperX robot descriptions.
    Wrist roll keeps the jaws parallel to world Y during a vertical approach.
    The receiving hand can instead grasp from the side with its jaws along Z.
    """
    sign = 1 if arm == "left" else -1
    dx, dy, z = np.asarray(xyz, float) - [-sign * .469, .5, .12705]
    waist = np.arctan2(sign * dy, sign * dx)
    pitch = 0. if side else np.pi/2
    tool = .069744 + .15
    radius = np.hypot(dx, dy) - tool * np.cos(pitch)
    down = -z - tool * np.sin(pitch)
    upper, fore = np.hypot(.05955, .3), .3
    offset = np.arctan2(.3, .05955)
    cos_elbow = (radius**2 + down**2 - upper**2 - fore**2) / (2 * upper * fore)
    if not -1 <= cos_elbow <= 1:
        raise PlanningError("Unreachable ViperX target")
    bend = np.arccos(cos_elbow)
    shoulder = (offset + np.arctan2(down, radius)
                - np.arctan2(fore * np.sin(bend), upper + fore * cos_elbow))
    elbow = bend - offset
    cmd = np.array([waist, shoulder, elbow, 0., pitch - shoulder - elbow,
                    np.pi/2 if side else waist, opening])
    if not np.all((cmd >= LOW) & (cmd <= HIGH)):
        raise PlanningError("ViperX joint limit exceeded")
    return cmd


# The native controller consumes radians for arm joints and normalized aperture.
# Its reset elbow alone exceeds the generic Gym Box high of 1.
LOW = np.array([-3.14158, -1.85005, -1.76278, -3.14158, -1.8675, -3.14158, 0.])
HIGH = np.array([3.14158, 1.25664, 1.6057, 3.14158, 2.23402, 3.14158, 1.])


class Servo:
    """Send simultaneous joint references with bounded proprioceptive correction."""
    def __init__(self, initial, step):
        self.q = np.array(initial, float).reshape(2, 7)
        self.reference = self.q.copy()
        self.bias = np.zeros((2, 6))
        self.step = step
        self.done = False

    def move(self, phase, ticks, *, left=None, right=None, settle=8):
        if self.done:
            return
        start = self.reference.copy()
        goal = np.array([left if left is not None else start[0],
                         right if right is not None else start[1]])
        for i in range(1, ticks + settle + 1):
            u = min(i / ticks, 1.)
            self.reference = start + (goal - start) * (u * (2. - u))
            cmd = self.reference.copy()
            if i > ticks:
                error = goal[:, :6] - self.q[:, :6]
                self.bias = np.clip(self.bias + .08 * error, -.065, .065)
            cmd[:, :6] += self.bias
            self.q, self.done = self.step(phase, np.clip(cmd, LOW, HIGH).reshape(14))
            if self.done:
                return


def approach(move, source, z, socket):
    """Start a high, open approach while the visual model grounds the objects."""
    right = source.xy + ([.022, 0.] if socket else [.007, 0.])
    left = joints("left", [*(socket.xy - [.022, 0.]), z + .14], 1.) if socket else None
    move("source approach", 36, left=left, right=joints("right", [*right, z + .14], 1.))


def manipulate(move, source, z, socket):
    """Grasp both parts for insertion, or pass a cube to the other hand."""
    # Objects may still be falling at reset. Infer resting height from the
    # short side of the square cross-section measured in the top image.
    def height(part):
        return z + float(np.clip(min(part.span)/2, .01, .025))

    def right(xy, h, width):
        return joints("right", [*xy, h], width)

    if socket:
        a, b = socket.xy - [.022, 0.], source.xy + [.022, 0.]

        def pair(phase, ticks, targets, heights, opening):
            left, r = targets
            move(phase, ticks, left=joints("left", [*left, heights[0]], opening),
                 right=right(r, heights[1], opening))

        low = height(socket), height(source)
        pair("lower", 24, (a, b), low, 1.)
        pair("grasp", 4, (a, b), low, 0.)
        high = (z + .13, z + .13)
        pair("lift", 28, (a, b), high, 0.)
        # Mirror wrist targets about the midpoint between the two robot bases.
        pair("align", 34, ([-.1, .5], [.1, .5]), high, 0.)
        pair("insert", 42, ([-.056, .5], [.056, .5]), high, 0.)
    else:
        a = source.xy + [.007, 0.]
        low, high = height(source), z + .12
        move("lower", 24, right=right(a, low, 1.))
        move("grasp", 4, right=right(a, low, 0.), settle=14)
        move("lift", 28, right=right(a, high, 0.))
        move("present", 36, right=right([.007, .5], high, 0.),
             left=joints("left", [-.08, .5, high], 1., side=True))
        receive = [-.014, .5, high]
        move("receive", 22, left=joints("left", receive, 1., side=True))
        move("secure", 5, left=joints("left", receive, 0., side=True), settle=14)
        move("release", 5, right=right([.007, .5], high, 1.))
