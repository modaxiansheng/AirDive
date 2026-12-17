"""Optional RGB-D contact strategies for independent dual cups and moka pots.

Run as python -m scripts.long_skills with the normal fast evaluator arguments.
All approach proposals use the initial agent view. Only full dispatch can
access the overhead view or command contact.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from airdive_fast import evaluate as fast, source
from airdive_v3 import bowls, compound, evaluate as v3, fixtures


def fingerprint():
    return sha256(bytes.fromhex(fast.fingerprint()) + b"scripts/long_skills.py\0"
                  + Path(__file__).read_bytes()).hexdigest()


def _dual(text):
    return (all(w in text for w in ("mug", "white", "yellow", "left plate", "right plate"))
            and not any(w in text for w in ("red mug", "pudding", "then", "before", "after")))


def _cup_plan(obs, text):
    """Pair by language, then clear the widest cup from the workspace first."""
    rims = compound._rims(obs)
    if len(rims) < 2:
        return []
    white = min(rims, key=lambda o: np.quantile(np.ptp(o.color, axis=1), .9))
    yellow = max(rims, key=compound._yellow)
    if white is yellow:
        return []
    first_left = text.index("left plate") < text.index("right plate")
    first_yellow = "yellow" in text.partition("mug")[0]
    left, right = (yellow, white) if first_left == first_yellow else (white, yellow)
    pairs = sorted([(left, -1), (right, 1)], key=lambda p: -p[0].size.mean())
    plan = []
    for i, (mug, side) in enumerate(pairs):
        # Grasp the first rim on the inboard side. After withdrawing the
        # wrist, cross the loaded plate at greater height on the second trip.
        direction = np.array([0., -side]) if i == 0 else np.array([1., 0.])
        offset = direction * (mug.size.mean()/2 - .004)
        h = obs.table_z + mug.h - .029
        target = source.Approach(np.r_[mug.xy+offset, h + (.123 if i == 0 else .178)],
                                 0. if i == 0 else np.pi/2)
        plan.append((target, side, offset, h))
    return plan


def _cups(obs, servo, text):
    if not _dual(text):
        return compound._cups(obs, servo, text)
    plan = _cup_plan(obs, text)
    if not plan:
        return False
    top = compound.overhead(servo.env, obs)
    plates = sorted((o for o in compound._parts(top, .005, .046)
                     if .11 < o.size[0] and o.size[1] < .19), key=lambda o: o.xy[1])
    if len(plates) != 2:
        return False
    for i, (target, side, offset, h) in enumerate(plan):
        plate = plates[0 if side < 0 else 1]
        ok = compound._carry(servo, target.xyz[:2], h, target.yaw, plate.xy+offset,
                             target.xyz[2], h+plate.h+(.008 if i == 0 else .011))
        if not ok or servo.done:
            break
        if i == 0:
            # Reorient above an initially free position to avoid clipping a rim.
            servo.move("right", obs.arms["right"].xyz, 1., np.pi/2, "return", limit=45)
            if servo.done:
                break
    return True


def _pots(obs, text, stove):
    """A small raised crown, with a much wider body visible underneath."""
    pots = [p for p in compound._parts(obs, .07, .17)
            if .009 < p.size[0] and p.size[1] < .026 and p.h > .115
            and np.ptp(p.points[:, 1]) > .065]
    count = 2 if re.search(r"\b(two|both)\b", text) else 1
    if count == 1 and len(pots) > 1 and ("left" in text or "right" in text):
        pots = [(min if "left" in text else max)(pots, key=lambda p: p.xy[1])]
    if len(pots) != count or (count > 1 and stove is None):
        return []
    if count > 1:
        pots.sort(key=lambda p: np.linalg.norm(p.xy-stove[:2]))
    return pots


def _knob(obs, pot):
    # Pinch below the lid crown. A vertical lift near the centerline reduces
    # the torque and the chance of dragging a loop handle on release.
    h = pot.h - .006
    return source.Approach(np.r_[pot.xy, obs.table_z+h+.19], 0.), h


def _power(text):
    return re.search(r"\b(?:turn|switch)\s+(?:on|(?:the )?stove on)\b", text)


def _moka(obs, servo, text):
    stoves = bowls.locate(compound.overhead(servo.env, obs))["stove"]
    if len(stoves) != 1:
        return False
    stove = stoves[0]
    pots = _pots(obs, text, stove)
    if not pots or (_power(text) and not fixtures.switch(obs, servo)):
        return False
    for i, pot in enumerate(pots):
        if servo.done:
            break
        target, h = _knob(obs, pot)
        dest = stove[:2] + np.array([.094*(i-(len(pots)-1)/2), 0.])
        if not compound._carry(servo, target.xyz[:2], obs.table_z+h, target.yaw,
                               dest, target.xyz[2], stove[2]+h+.008):
            break
    return True


def propose(obs, text):
    if _dual(text):
        plan = _cup_plan(obs, text)
        return plan[0][0] if plan else None
    if "moka" in text and "stove" in text and not _power(text):
        stoves = bowls.locate(obs)["stove"] if re.search(r"\b(two|both)\b", text) else []
        pots = _pots(obs, text, stoves[0] if len(stoves) == 1 else None)
        return _knob(obs, pots[0])[0] if pots else None
    return source.propose(obs, text)


class Compound:
    @staticmethod
    def handle(obs, servo, instruction):
        text = instruction.lower()
        if _dual(text):
            return _cups(obs, servo, text)
        if "moka" in text and "stove" in text:
            return _moka(obs, servo, text)
        return compound.handle(obs, servo, instruction)


@contextmanager
def long_policy():
    """Include the fast policy, preserving per-episode overhead capture."""
    with fast.fast_policy():
        previous = v3.SKILLS["compound"], fast.propose, v3.fingerprint
        try:
            v3.SKILLS["compound"], fast.propose, v3.fingerprint = Compound, propose, fingerprint
            yield
        finally:
            v3.SKILLS["compound"], fast.propose, v3.fingerprint = previous


if __name__ == "__main__":
    with long_policy():
        v3.main()
