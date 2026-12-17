"""Composable vessel placements for unfamiliar instructions and appearances."""
import re
from dataclasses import replace

import numpy as np

from airdive_v3 import compound as base
from airdive_v3 import fixtures


def _cup_in_bay(obs, servo, text):
    rims = base._rims(obs)
    dividers = [o for o in base._parts(obs, .145, .22) if o.size[1] > .25]
    if not rims or not dividers:
        return False
    mug = max(rims, key=base._yellow) if "yellow" in text else max(rims, key=lambda m: len(m.points))
    caddy = max(dividers, key=lambda o: len(o.points))
    side = 1 if "front" in text else -1
    goal = caddy.xy + np.array([side*caddy.size[0]/4, 0.])
    # Carry by the rim, then let the base enter the bay before opening.
    offset = np.array([mug.size.mean()/2 - .004, 0.])
    grasp = obs.table_z + mug.h - .029
    base._carry(servo, mug.xy + offset, grasp, np.pi/2, goal + offset,
                grasp + caddy.h + .06, obs.table_z + caddy.h + .024)
    return True


def _prepare(obs, servo, text):
    power = re.search(r'\b(?:turn|switch)\s+(?:on|(?:the )?stove on)\b', text)
    return not power or fixtures.switch(obs, servo)


def _pan(obs, servo, text):
    """Pinch the elevated handle, allowing for its distance to the pan centre."""
    from airdive_v3.bowls import locate
    top = base.overhead(servo.env, obs)
    stoves = locate(top)["stove"]
    pans = [p for p in base._parts(top, .015, .08)
            if .016 < p.size[0] < .045 and .065 < p.size[1] < .12
            and .17 < np.ptp(p.points[:, 0]) < .25 and np.ptp(p.points[:, 1]) > .29]
    if len(pans) != 1 or not stoves:
        return False
    pan, stove = pans[0], stoves[0]
    radius = np.ptp(pan.points[:, 0]) / 2
    endpoints = np.array([pan.points[:, 1].min(), pan.points[:, 1].max()])
    span = pan.xy[1]-endpoints[np.argmax(abs(endpoints-pan.xy[1]))]
    offset = np.array([0., span-np.sign(span)*radius])
    if not _prepare(obs, servo, text):
        return False
    base._carry(servo, pan.xy, obs.table_z+pan.h-.011, np.pi/2, stove[:2]+offset,
                obs.table_z+.24, stove[2]+pan.h)
    return True


def _single_burner(obs, servo, text):
    """Find the low, round hotplate next to the control, independent of colour."""
    knob = fixtures.knob(obs)
    pots = [o for o in base._parts(obs, .07, .17)
            if .009 < o.size[0] and o.size[1] < .026 and o.h > .115
            and np.ptp(o.points[:, 1]) > .065]
    if knob is None or len(pots) != 1 or re.search(r'\b(both|two)\b', text):
        return False
    plates = [o for o in base._parts(base.overhead(servo.env, obs), .015, .08)
              if .10 < o.size[0] and o.size[1] < .15 and .02 < o.h < .05
              and .10 < np.linalg.norm(o.xy-knob[:2]) < .20]
    if len(plates) != 1:
        return False
    if not _prepare(obs, servo, text):
        return False
    pot, plate = pots[0], plates[0]
    ends = pot.points[:, 1]-pot.xy[1]
    reach = ends[np.argmax(abs(ends))]
    offset = np.array([0., .74 * reach])
    height = obs.table_z + .68*pot.h
    base._carry(servo, pot.xy+offset, height, np.pi/2, plate.xy+offset,
                height+.22, height+plate.h+.01, retreat=offset)
    return True


def _red_region(obs):
    """Exclude distractor rims before dispatch to the original mug skill."""
    rims = base._rims(obs)
    red = [m for m in rims if m.color[:, 0].mean() > 1.2*m.color[:, 1].mean()]
    if len(red) != 1:
        return None
    points, valid = base.crop(obs.camera, (0, 0, 1000, 1000))
    depth = obs.camera.depth.copy()
    for mug in rims:
        if mug is not red[0]:
            depth[valid & (np.linalg.norm(points[..., :2]-mug.xy, axis=-1) < .084)] = 0
    return replace(obs, camera=replace(obs.camera, depth=depth))


def handle(obs, servo, instruction):
    if "red mug" in instruction.lower() and "plate" in instruction.lower():
        obs = _red_region(obs)
        if obs is None:
            return False
    before = servo.env.steps
    if base.handle(obs, servo, instruction):
        return True
    if servo.done or servo.env.steps != before:
        return False
    text = re.sub(r'\bcup\b', 'mug', instruction.lower())
    if "mug" in text and ("caddy" in text or "compartment" in text):
        return _cup_in_bay(obs, servo, text)
    if "pan" in text.split() and "stove" in text:
        return _pan(obs, servo, text)
    if "moka" in text and "stove" in text:
        return _single_burner(obs, servo, text)
    return False
