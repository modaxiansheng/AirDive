"""Object on a scale, phone on a phone stand, stapler on a mat: what bind leaves open. Install after bind and route.

  1. scale: the base asks the model for "the object". The sentence names it, so ask for the bell, the stapler, the mouse.
  2. target missing in the answer (same box twice, or a box around the whole view): one extra question for it, before size decides.
  3. a resting robot hand over the scale joins its region and raises its height: cut the hands out of the depth first.
  4. a scale is loaded on its pan, the highest level layer, not on the middle of its case.
  5. the reach test for a stand or a scale uses all wrist inclinations that the carry may use (bind.STEEPER), not the first three.
  6. a wrist that was inclined for one place goes upright again for the next approach if the arm model reaches both ends upright.

Only sentences whose (source, receiver) is in PAIRS are touched. No model call is added when the answer names both things.
"""
from __future__ import annotations
from dataclasses import replace
import re

import cv2
import numpy as np

from airdive.planner import Plan, PlanningError
from scripts import twin_eval as twin, twin_table as table

PAIRS = {("object", "scale"), ("phone", "stand"), ("stapler", "mat")}
ASKED = {"scale": "scale", "stand": "phone stand"}
LAYER = .004
_base = {}
NOTES = []
_roles = [None]
_table = [None]


def accepts(text):
    """(source, receiver) of a sentence this module acts on, else None."""
    import twin_F
    if twin_F.parse472(text) is not None:
        return None
    r = twin_F.intent(text)
    return (r.source, r.receiver) if r is not None and (r.source, r.receiver) in PAIRS else None


def intent(base):
    def named(text):
        import bind
        r = base(text)
        if r is None or (r.source, r.receiver) != ("object", "scale") or "the object" not in r.query:
            return r
        noun = bind.noun_of(text, "object")
        return r if noun == "object" else replace(r, query=r.query.replace("the object", "the "+noun))
    return named


def active():
    r = _roles[0]
    return r is not None and (r.source, r.receiver) in PAIRS


def scene(obs, roles):
    import bind, relook
    _roles[0], _table[0] = roles, float(obs.table_z)
    if roles.receiver != "scale":
        return _base["scene"](obs, roles)
    clean, mask = relook.without_hands(obs, {})
    if mask is None or not mask.any():
        return _base["scene"](obs, roles)
    NOTES.append(dict(hand_cut=int(mask.sum())))
    return _base["scene"](clean, roles)


def pan(obs, d):
    """Middle of the highest level layer. None when it is too small to carry anything."""
    if d.points is None:
        return None
    top = d.points[d.points[:, 2] > obs.table_z+d.height-LAYER, :2]
    if len(top) < 60:
        return None
    mid, size, _ = cv2.minAreaRect(np.ascontiguousarray(top, dtype="float32"))
    return np.array(mid) if min(size) > .04 else None


def complete(obs, parts, roles, plan, note):
    """A plan with both boxes, or the plan as it was."""
    import bind
    name = ASKED.get(roles.receiver)
    if name is None:
        return plan
    sb, db = bind.answers(plan)
    if sb is None or not bind.usable(sb):
        return plan
    twice = db is not None and twin.overlap(sb, db) > .6
    if db is not None and bind.usable(db) and not twice:
        return plan
    near = max(parts, key=lambda p: twin.overlap(p.box, sb), default=None)
    noun, missing = bind.noun_of(obs.instruction, roles.source), "target"
    if twice and near is not None and twin.overlap(near.box, sb) >= bind.AGREE:
        a, b = bind.shape(near, roles.source, noun), bind.shape(near, roles.receiver)
        if b is not None and (a is None or b > a):
            missing = "source"
    box = bind.ask(obs, name if missing == "target" else noun, sb, note)
    note["completed"] = dict(missing=missing, box=box)
    if box is None:
        return plan
    pair = (sb, box) if missing == "target" else (box, sb)
    return Plan(plan.action if plan is not None else "pick", *map(tuple, pair))


def choose(obs, parts, roles, plan, note):
    if not active():
        return _base["choose"](obs, parts, roles, plan, note)
    import bind
    src, dst = _base["choose"](obs, parts, roles, complete(obs, parts, roles, plan, note), note)
    if roles.receiver == "scale" and dst is not None:
        mid = pan(obs, dst)
        if mid is not None and np.linalg.norm(mid-dst.xy) < dst.size[1]/2:
            note["pan"] = mid.tolist()
            dst.xy, dst.cap = mid.copy(), mid.copy()        # in place: bind compares regions by identity
    if roles.receiver in ASKED and dst is not None:
        bind.S.target = dst             # the carry may incline as far as the reach test assumed
    return src, dst


def target_ok(obs, roles, src, p):
    import bind
    if not active() or roles.receiver not in ASKED:
        return _base["target_ok"](obs, roles, src, p)
    leans, bind.reaches.__defaults__ = bind.reaches.__defaults__, (bind.LEANS+bind.STEEPER,)
    try:
        return _base["target_ok"](obs, roles, src, p)
    finally:
        bind.reaches.__defaults__ = leans


def hover(servo, pose):
    import relook
    arm, high, yaw, pinch = pose
    if active() and servo.lean.get(arm, (0., 0.))[0] > 0:
        low = np.r_[high[:2], _table[0]+pinch]
        if relook.upright_ok(arm, [high, low], yaw).all():
            servo.lean[arm] = (0., 0.)
            NOTES.append(dict(upright=arm, at=np.asarray(high).tolist()))
    return _base["hover"](servo, pose)


def install():
    if _base:
        return
    import bind, relook, twin_F
    relook.robot()
    _base.update(scene=table.scene, choose=bind.choose, target_ok=bind.target_ok, hover=table.hover)
    table.scene, table.hover, bind.choose, bind.target_ok = scene, hover, choose, target_ok
    table.intent, twin_F.intent = intent(table.intent), intent(twin_F.intent)
