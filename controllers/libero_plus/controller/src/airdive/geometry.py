"""RGB-D geometry inside a language-grounded crop. No object IDs or task metadata."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .api import Camera, Observation
from .planner import Box, PlanningError


@dataclass
class Contact:
    xyz: np.ndarray
    top: float
    yaw: float
    span: float


def crop(camera: Camera, box: Box):
    """Back-project a tight box. T maps OpenCV rays to world, depth is axial."""
    h, w = camera.depth.shape
    x0, y0, x1, y1 = np.rint(np.array(box) * [w, h, w, h] / 1000).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise PlanningError("subpixel crop")
    depth = camera.depth[y0:y1, x0:x1].astype(float)
    ys, xs = np.indices(depth.shape)
    pixels = np.stack((xs + x0, ys + y0, np.ones_like(xs)), axis=-1)
    rays = pixels @ (camera.T[:3, :3] @ np.linalg.inv(camera.K)).T
    points = rays * depth[:, :, None] + camera.T[:3, 3]
    valid = (depth > 0) & np.isfinite(points).all(axis=2)
    if not valid.any():
        raise PlanningError("no metric depth in box")
    return points, valid


def _component(mask):
    # Prefer foreground near the predicted centre over a partial neighbour at an edge.
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if n < 2:
        raise PlanningError("no foreground above table")
    size = np.array(mask.shape[::-1])
    dist = np.linalg.norm((centres[1:] + .5) / size - .5, axis=1)
    score = stats[1:, cv2.CC_STAT_AREA] * np.exp(-6 * dist**2)
    return labels == (1 + score.argmax())


def contact(obs: Observation, box: Box) -> Contact:
    cloud, valid = crop(obs.camera, box)
    z = cloud[:, :, 2] - obs.table_z
    mask = _component(valid & (z > .005) & (z < .42))
    points = cloud[mask]
    if len(points) < 6:
        raise PlanningError("too few valid foreground pixels")
    top = float(np.quantile(points[:, 2], .976))
    # Top points are less biased towards the camera than side-wall returns.
    cap = points[points[:, 2] >= top - .009, :2]
    if len(cap) < 6:
        cap = points[:, :2]
    _, axes = np.linalg.eigh(np.cov(cap.T))
    uv = cap @ axes
    lo, hi = np.quantile(uv, [.02, .98], axis=0)
    centre = axes @ ((lo + hi) * .5)
    normal = axes[:, 0]
    span = float(hi[0] - lo[0])
    if span > .078:  # a wide rim: pinch one side, not the empty centre
        normal = obs.camera.T[:2, 3] - centre
        normal /= max(1e-6, np.linalg.norm(normal))
        side = (cap - centre) @ normal
        centre += normal * (np.quantile(side, .98) - .004)
    # A parallel jaw is invariant to half-turns. yaw=0 opens along world Y.
    yaw = float(np.arctan2(normal[1], normal[0]) % np.pi - np.pi / 2)
    if hi[1] - lo[1] < span * 1.2 and span <= .078:
        yaw = 0.
    height = top - obs.table_z
    pinch = max(.012, height - min(.037, height * .52))
    return Contact(np.r_[centre, obs.table_z + pinch], top, yaw, span)


def destination(obs: Observation, box: Box) -> np.ndarray:
    cloud, valid = crop(obs.camera, box)
    z = cloud[:, :, 2] - obs.table_z
    valid &= (z > -.03) & (z < .43)
    if not valid.any():
        raise PlanningError("destination outside workspace")
    h, w = valid.shape
    ys, xs = np.nonzero(valid)
    distance = ((xs + .5) / w - .5)**2 + ((ys + .5) / h - .5)**2
    pts = cloud[valid]
    centre = np.median(pts[distance <= max(.04, distance.min())], axis=0)
    centre[2] = max(obs.table_z, float(np.quantile(pts[:, 2], .95)))
    return centre


def choose_arm(obs, point):
    return min(obs.arms, key=lambda a: np.linalg.norm(obs.arms[a].xyz[:2] - point[:2]))
