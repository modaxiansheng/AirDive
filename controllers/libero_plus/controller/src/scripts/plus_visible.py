"""Single-camera LIBERO-Plus rules with RGB-D can segmentation and geometric fallbacks.

Run with the same CPU Mesa environment and fixed inventory as scripts.plus_rules.
Only observed pixels and proprioception are used. All original timings and
native success conditions apply, including the wrist clearing motion.
"""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from airdive_transfer import bowls, compound, groceries
from airdive_v3 import bowls as tableware, evaluate, fixtures, groceries as packages
from scripts import plus_rules as base


OUT = base.ROOT/"results/smoke/visible28"
_config, _skills, _audit = base.config, base.skills, base.audit


def config():
    cfg = _config()
    cfg["code"] = sha256(bytes.fromhex(cfg["code"]) + b"scripts/plus_visible.py\0" +
                         Path(__file__).read_bytes()).hexdigest()
    return cfg


def normalize(text):
    text = re.sub(r"\b(?:round|rounded|curved) (?:container|vessel)\b", "bowl", text)
    text = re.sub(r"\bsmall (?:glazed )?(?:ceramic|porcelain) dish\b", "ramekin", text)
    return re.sub(r"\bflat (?:serving )?dish\b", "plate", text)


def components(xyz, lower, upper, minimum):
    z = xyz[..., 2]
    for ix in tableware._components((z > lower) & (z < upper), minimum=minimum):
        lo, hi = np.quantile(xyz[ix], [.01, .99], axis=0)
        yield (lo[:2]+hi[:2])/2, hi[:2]-lo[:2], hi[2]


def can_pair(obs):
    """Split touching packages at lid height, then compare exposed side labels."""
    xyz, channels = fixtures._scene(obs)
    z = xyz[..., 2]
    found = []
    for xy, span, height in components(xyz, .075, .095, 22):
        if not .053 < min(span) <= max(span) < .075:
            continue
        # Read the curved wall below the reflective metal top.
        wall = ((z > .012) & (z < height-.012)
                & (np.sum((xyz[..., :2]-xy)**2, axis=-1) < .038**2))
        if wall.sum() < 8:
            continue
        red, _, blue = np.mean(channels[:, wall], axis=1)
        contrast = (red-blue)/max(1., red+blue)
        found.append((contrast, dict(xy=xy, size=span, height=float(height))))
    if len(found) != 2:
        return {}
    found.sort(key=lambda item: item[0])
    if found[1][0]-found[0][0] < .08:
        return {}
    return {name: dict(item, name=name) for name, (_, item) in
            zip(("alphabet soup", "tomato sauce"), found)}


def basket(obs):
    direct = packages.detect(base.project(obs)).get("basket")
    if direct is not None:
        return direct
    # The outer edge may be clipped by a viewpoint perturbation.
    xyz, _ = fixtures._scene(obs)
    matches = [dict(xy=xy, size=span, height=float(h), name="basket")
               for xy, span, h in components(xyz, .005, .195, 150)
               if .095 < min(span) and .13 < max(span) < .22 and .11 < h < .18]
    return matches[0] if len(matches) == 1 else None


def load_basket(obs, servo, text):
    names = packages.items(text)
    if not names or len(names) > 2 or not set(names) <= {"alphabet soup", "tomato sauce"}:
        return groceries.handle(obs, servo, text)
    # The first frame can be occluded by the wrist. Fuse a matching label only
    # when the new observation agrees on location after uncovering the scene.
    current = servo.env.observe()
    cans = can_pair(current)
    box = basket(current)
    if not cans or box is None:
        return groceries.handle(obs, servo, text)
    for name, old in can_pair(obs).items():
        if np.linalg.norm(old["xy"]-cans[name]["xy"]) < .008:
            cans[name]["xy"] = (old["xy"] + cans[name]["xy"])/2
    for i, name in enumerate(names):
        offset = np.array([.034*(len(names)-1-2*i), 0.])
        for attempt in range(2):
            if servo.done:
                return True
            if packages.carry(servo, cans[name], box, obs.table_z, offset, attempt, cans.values()):
                break
            # A dropped package may have moved. Do not repeat a stale grasp.
            updated = can_pair(servo.env.observe())
            if name not in updated:
                return True
            cans[name] = updated[name]
    return True


def place_bowl(obs, servo, text):
    text = normalize(text)
    before = servo.env.steps
    if bowls.handle(obs, servo, text):
        return True
    parsed = tableware._parse(text)
    if not parsed or parsed[1] != "plate" or servo.done or servo.env.steps != before:
        return False
    # When lighting masks the dish's red trim, look for thin round supports.
    scene = tableware.locate(obs)
    xyz, _ = fixtures._scene(obs)
    for kind, low, high, short, long in (
            ("plate", .002, .021, .10, .16), ("ramekin", .034, .046, .068, .096)):
        if scene[kind]:
            continue
        matches = [np.r_[xy, h+obs.table_z] for xy, size, h in components(xyz, low, high, 70)
                   if short < min(size) <= max(size) < long and min(size) > .86*max(size)]
        if len(matches) == 1:
            scene[kind] = matches
    source = tableware._select(scene, parsed[0], obs.table_z)
    if source is None or not scene["plate"]:
        return False
    tableware.transfer(servo, source, scene["plate"][0])
    return True


def combined(obs, servo, text):
    before = servo.env.steps
    if compound.handle(obs, servo, text):
        return True
    if "moka" not in text or "stove" not in text or servo.done or servo.env.steps != before:
        return False
    # Retry the knob shape test on luminance when the lighting has a colour cast.
    grey = obs.camera.rgb.mean(axis=2, keepdims=True).astype(np.uint8)
    neutral = replace(obs, camera=replace(obs.camera, rgb=np.repeat(grey, 3, axis=2)))
    return compound._single_burner(neutral, servo, text)


@contextmanager
def skills():
    changes = {"groceries": load_basket, "bowls": place_bowl, "compound": combined}
    with _skills(), patch.dict(evaluate.SKILLS, {
            key: SimpleNamespace(handle=fn) for key, fn in changes.items()}):
        yield


def audit(folder, cfg):
    summary = _audit(folder, cfg)
    summary["policy"] = "visible_rules"
    return summary


if __name__ == "__main__":
    with patch.multiple(base, OUT=OUT, config=config, skills=skills, audit=audit):
        base.main()
