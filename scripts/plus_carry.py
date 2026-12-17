"""Recover occluded packages by separating caps, carton ridges and can walls.

Only the perturbed RGB-D view and measured gripper feedback enter this skill.
The depth bands are measured in metres above the observed support surface.
"""
from contextlib import contextmanager
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from airdive_v3 import evaluate, fixtures, groceries as packages
from scripts import plus_visible as visible

_items = packages.items
CANS = {"alphabet soup", "tomato sauce"}


def items(text):
    text = re.sub(r"\b(?:woven|wicker|braided) (?:carrier|container|bin)\b", "basket", text.lower())
    text = re.sub(r"\b(?:liquid )?(?:condiment|sauce|seasoning) for (?:salads?|greens)\b",
                  "salad dressing", text)
    return _items(text)


def parts(xyz, rgb, band):
    z = xyz[..., 2]
    for ix in visible.tableware._components((z > band[0]) & (z < band[1]), minimum=18):
        points = xyz[ix]
        lower, upper = np.quantile(points, [.01, .99], axis=0)
        center, size = (lower[:2] + upper[:2]) / 2, upper[:2] - lower[:2]
        near = points[:, 2] > upper[2] - .005
        colors = rgb[:, ix[0], ix[1]].T
        yield center, size, float(upper[2]), points[near, :2], colors[near].mean(0), colors.mean(0)


def cans(xyz, rgb):
    """Compare the labels if a pair is visible, use strong wall colour for a singleton."""
    z = xyz[..., 2]
    found = []
    for xy, size, h, *_ in parts(xyz, rgb, (.065, .098)):
        if not (.052 < min(size) <= max(size) < .076 and .073 < h < .095):
            continue
        radial = np.sum((xyz[..., :2]-xy)**2, axis=-1)
        if np.count_nonzero((radial < .032**2) & (z > h+.01)) > 8:
            continue
        wall = (radial < .038**2) & (z > .012) & (z < h-.012)
        if wall.sum() < 8:
            continue
        r, _, b = rgb[:, wall].mean(1)
        found.append(((r-b) / max(1., r+b), dict(xy=xy, size=size, height=h)))
    found.sort(key=lambda p: p[0])
    if len(found) == 2 and found[1][0]-found[0][0] > .08:
        return {name: dict(obj, name=name) for name, (_, obj) in
                zip(("alphabet soup", "tomato sauce"), found)}
    if len(found) == 1:
        score, obj = found[0]
        if score > .15 or score < -.045:
            name = "tomato sauce" if score > 0 else "alphabet soup"
            return {name: dict(obj, name=name)}
    return {}


def tall(xyz, rgb):
    """Separate overlapping packages above the can lids, then locate the top ridge."""
    found = {}
    for xy, size, h, top, cap, color in parts(xyz, rgb, (.102, .19)):
        small, large = sorted(size)
        if .119 < small and large < .215 and .12 < h < .18:
            name = "basket"
        elif .015 < small and large < .036 and .106 < h < .127:
            name = "bbq sauce"
            xy = top.mean(0)
        elif .018 < small and large < .045 and .128 < h < .17:
            r, g, b = cap
            if g > max(r, b)+4:
                name = "salad dressing"
            elif np.ptp(cap) < 18 and min(cap) > 40:
                name = "ketchup"
            else:
                continue
            xy = top.mean(0)
        elif .018 < small and .045 <= large < .065 and .127 < h < .165:
            ridge = np.ptp(top, axis=0)
            if min(ridge) > .012 or max(ridge) < .03:
                continue
            # A folded carton can present a single side. The top seam lies
            # over its centre and reveals the missing half of its footprint.
            xy = (top.min(0)+top.max(0))/2
            size = np.maximum(size, max(ridge)*.95)
            _, g, b = color
            name = "orange juice" if g-b > .2*g else "milk"
        else:
            continue
        found.setdefault(name, []).append(dict(name=name, height=h, xy=xy, size=size))
    return {name: opts[0] for name, opts in found.items() if len(opts) == 1}


def detect(obs):
    xyz, rgb = fixtures._scene(obs)
    found = tall(xyz, rgb)
    found.update(cans(xyz, rgb))
    for name, obj in packages.detect(visible.base.project(obs)).items():
        if name not in CANS:
            found.setdefault(name, obj)
    return found


def load_basket(obs, servo, text):
    goals = items(text)
    if not goals:
        return False
    objects = detect(servo.env.observe())
    if any(name not in objects for name in [*goals, "basket"]):
        return visible.load_basket(obs, servo, text)
    box = objects["basket"]
    for i, name in enumerate(goals):
        if any(np.linalg.norm(objects[name]["xy"] - objects[n]["xy"]) < .025 for n in goals[:i]):
            return False
    for i, name in enumerate(goals):
        offset = np.array([0., (i-(len(goals)-1)/2)*.066])
        if set(goals) <= CANS:
            offset = np.array([.034*(len(goals)-1-2*i), 0.])
        for attempt in range(2):
            if servo.done:
                return True
            if packages.carry(servo, objects[name], box, obs.table_z, offset, attempt, objects.values()):
                break
            if servo.done:
                return True
            updated = detect(servo.env.observe())
            if name not in updated:
                return True
            objects[name] = updated[name]
    return True


@contextmanager
def skills():
    """Apply inside the perturbed-camera policy, keeping its observation path."""
    with patch.dict(evaluate.SKILLS, groceries=SimpleNamespace(handle=load_basket)), \
            patch.object(packages, "items", items):
        yield
