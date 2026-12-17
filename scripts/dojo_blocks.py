"""Ground a block transfer from visible horizontal faces in one RGB-D view."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
import re

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import Box, Plan, PlanningError
from scripts.dojo_language import ordered_stack


@dataclass
class Block:
    box: Box
    xy: np.ndarray
    height: float
    side: float
    colour: str | None
    hue: float | None = None


def _face_hue(rgb):
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, 0]
    visible = hsv[(hsv[:, 1] >= 65) & (hsv[:, 2] >= 45), 0]
    if len(visible) < max(6, len(rgb) * .3):
        return None
    # The two ends of the OpenCV hue interval meet at red.
    vector = np.mean(np.exp(1j * (np.pi / 90) * visible))
    if abs(vector) < .92:
        return None
    return float((np.angle(vector) * 90 / np.pi) % 180)


def _assign_colours(blocks, expected):
    """Assign each requested colour once, deferring on a weak or ambiguous match."""
    palette = dict(red=0, orange=16, yellow=30, green=60, cyan=90,
                   blue=118, purple=144, pink=164)
    if (len(blocks) != len(expected) or not expected.issubset(palette)
            or any(b.hue is None for b in blocks)):
        return {}
    ranked = []
    for names in permutations(sorted(expected)):
        errors = [abs((b.hue-palette[name]+90) % 180-90) for b, name in zip(blocks, names)]
        ranked.append((sum(errors), max(errors), names))
    ranked.sort()
    cost, largest, labels = ranked[0]
    if largest > 13 or (len(ranked) > 1 and ranked[1][0] - cost < 7):
        return {}
    return dict(zip(labels, blocks))


def _colour(rgb):
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, 0]
    hue, saturation, value = hsv.T
    visible = (saturation >= 65) & (value >= 45)
    if visible.sum() < max(6, len(rgb) * .3):
        return None
    # Pool votes over the top face to reduce the influence of shadows and highlights.
    indices = np.digitize(hue[visible], [7, 22, 35, 86, 99, 133, 154, 171]) % 8
    counts = np.bincount(indices, minlength=8)
    if counts.max() <= .5 * len(indices):
        return None
    return ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")[counts.argmax()]


def _box(x, y, w, h, centre, width, height):
    # Enclose all visible sides while centring the destination crop on the top.
    cx, cy = centre
    dx, dy = max(cx - x, x + w - cx), max(cy - y, y + h - cy)
    edges = (cx - dx, cy - dy, cx + dx, cy + dy)
    if any(a < 0 or a > dim for a, dim in zip(edges, (width, height) * 2)):
        return None
    return tuple(int(f(a * 1000 / dim)) for a, dim, f in
                 zip(edges, (width, height) * 2, (np.floor, np.floor, np.ceil, np.ceil)))


def _blocks(obs, *, contextual=False):
    cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    z = cloud[:, :, 2] - obs.table_z
    height, width = z.shape
    mask = valid & (z > .006) & (z <= .105)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (area < 12 or min(w, h) < 4 or x == 0 or y == 0 or
                x + w == width or y + h == height):
            continue
        region = np.s_[y-1:y+h+1, x-1:x+w+1]
        part = labels[region] == label
        ring = cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~part
        around = z[region][ring]
        # A nearby finger can border a whole block face. Allow this only
        # when at least half of the surrounding pixels show the table.
        table_fraction = np.mean(np.abs(around) <= .006)
        above_limit = .30 if table_fraction >= .5 else .08
        if np.mean(around > .105) > above_limit or table_fraction < .3:
            continue
        local = z[region]
        top = float(np.quantile(local[part], .90))
        face = part & (np.abs(local - top) <= .0035)
        if face.sum() < max(9, area * .13):
            continue
        points = cloud[region][face, :2].astype(np.float32)
        centre, lengths, _ = cv2.minAreaRect(points)
        small, large = sorted(lengths)
        if not (.015 <= small <= large <= .078 and large <= 1.45 * small):
            continue
        side = (small + large) / 2
        if not .55 * side <= top <= 2.65 * side:
            continue
        if cv2.contourArea(cv2.convexHull(points)) < .65 * small * large:
            continue
        # Project the fitted top rather than the centre of a partially visible side.
        camera = obs.camera
        world = np.array([*centre, obs.table_z + top])
        pixel = camera.K @ (camera.T[:3, :3].T @ (world - camera.T[:3, 3]))
        if pixel[2] <= 0 or not np.isfinite(pixel).all():
            continue
        box = _box(x, y, w, h, pixel[:2] / pixel[2] + .5, width, height)
        if box is not None:
            pixels = obs.camera.rgb[region][face]
            yield Block(box, np.asarray(centre), top, side, _colour(pixels),
                        _face_hue(pixels) if contextual else None)


def _overlap(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def stack_plan(obs, history, *, contextual=False):
    """Return one visible pick-and-place pair, or defer on uncertain geometry."""
    text = obs.instruction.lower()
    ordered = ordered_stack(text)
    if ordered:
        following = ordered_stack(text, 1)
        if not following or ordered_stack(text, 2):
            return None
    elif not re.search(r"\bstack (?:the )?(?:three|3) (?:blocks|cubes)\b", text):
        return None
    elif re.search(r"\b(?:order|bottom|top|onto|on)\b", text):
        return None
    try:
        blocks = list(_blocks(obs, contextual=contextual))
    except (PlanningError, np.linalg.LinAlgError):
        return None
    if len(blocks) != 3 and not (history and len(blocks) == 2):
        return None
    if any(_overlap(a.box, b.box) for a, b in combinations(blocks, 2)):
        return None
    if max(b.side for b in blocks) > 1.4 * min(b.side for b in blocks):
        return None
    low, *_, high = sorted(blocks, key=lambda b: b.height)
    second = len(blocks) == 2
    if second:
        # A previous release is insufficient evidence. Check for a double-height top.
        if not (1.6 <= high.height / low.height <= 2.4 and low.height >= .6 * low.side):
            return None
    elif high.height > 1.35 * low.height:
        return None
    if ordered:
        names = (following if second else ordered)[1]
        by_colour = {b.colour: b for b in blocks}
        expected = {name.rsplit(" ", 1)[0] for name in names + following[1]}
        if contextual and set(by_colour) != expected:
            by_colour = _assign_colours(blocks, expected)
        if len(by_colour) != len(blocks) or set(by_colour) != expected:
            return None
        source, target = (by_colour.get(name.rsplit(" ", 1)[0]) for name in names)
        if source is None or target is None or (second and target is not high):
            return None
    elif second:
        source, target = low, high
    else:
        left, target, right = sorted(blocks, key=lambda b: b.box[0] + b.box[2])
        source = min((left, right), key=lambda b: np.linalg.norm(b.xy - target.xy))
    return Plan("pick", source.box, target.box)
