"""Geometry-first multi-object transfers using only RGB-D and proprioception."""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from airdive.geometry import crop
from airdive.planner import PlanningError
from .view import overhead


@dataclass
class Part:
    xy: np.ndarray
    h: float
    size: np.ndarray
    yaw: float
    color: np.ndarray
    points: np.ndarray


def _parts(obs, lower, upper):
    """Profile visible components by their upper contour and full point cloud."""
    try:
        cloud, valid = crop(obs.camera, (0, 0, 1000, 1000))
    except PlanningError:
        return
    cloud[..., 2] -= obs.table_z
    mask = valid & (cloud[..., 2] > lower) & (cloud[..., 2] < upper)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, n):
        if stats[i, 4] < 30:
            continue
        use = lab == i
        points = cloud[use]
        h = float(np.quantile(points[:, 2], .998))
        rim = points[points[:, 2] >= h - .0035, :2]
        if len(rim) < 8:
            continue
        center, sides, angle = cv2.minAreaRect(np.ascontiguousarray(rim, dtype=np.float32))
        yaw = np.deg2rad(angle) - (np.pi / 2 if sides[0] < sides[1] else 0.)
        yield Part(np.array(center), h, np.sort(sides), yaw, obs.camera.rgb[use], points)


def _carry(servo, source, height, yaw, destination, clearance, release, turn=0., retreat=None):
    def move(xy, z, opening, phase, angle=yaw, dwell=0):
        if servo.done:
            return
        servo.move("right", np.r_[xy, z], opening, angle, phase, dwell=dwell,
                   limit=50 if phase in ("approach", "transport") else 36,
                   tolerance=.004 if phase in ("lower", "place") else .008)
    # Translation can finish long before the wrist completes a quarter turn.
    # Settle above the rim so neither finger strikes its top while descending.
    move(source, clearance, 1., "approach", dwell=20 if abs(yaw) > 1. else 0)
    move(source, height, 1., "lower")
    move(source, height, 0., "grasp", dwell=10)
    move(source, height+.042, 0., "verify")
    if servo.done:
        return True
    if servo.env.proprio()["right"].opening < .018:
        move(source, clearance, 1., "clear")
        return False
    move(source, clearance, 0., "lift")
    move(destination, clearance, 0., "transport", yaw+turn)
    move(destination, release, 0., "place", yaw+turn)
    move(destination, release, 1., "release", yaw+turn, 9)
    if retreat is not None:
        # Clear loop handles before lifting to avoid re-hooking the vessel.
        destination = destination + retreat
        move(destination, release, 1., "unhook", yaw+turn)
    move(destination, clearance, 1., "retract", yaw+turn)
    return True


def _rims(obs):
    return [o for o in _parts(obs, .07, .17) if .065 < o.size[0]
            and o.size[1] < .125 and o.size[0] > .75 * o.size[1]]


def _yellow(o):
    return np.quantile(o.color[:, 1].astype(float) - o.color[:, 2], .95)


def _cups(obs, servo, text):
    z = obs.table_z
    rims = _rims(obs)
    if not rims:
        return False
    top = overhead(servo.env, obs)
    plates = [o for o in _parts(top, .005, .046) if .11 < o.size[0] and o.size[1] < .19]
    plates.sort(key=lambda o: o.xy[1])
    two = "left plate" in text and "right plate" in text
    if not plates or (two and (len(plates) < 2 or len(rims) < 2)):
        return False
    white = min(rims, key=lambda o: np.quantile(np.ptp(o.color, axis=1), .9))
    yellow = max(rims, key=_yellow)
    if two:
        first_is_left = text.index("left plate") < text.index("right plate")
        first_is_yellow = "yellow" in text.partition("mug")[0]
        left, right = (yellow, white) if first_is_left == first_is_yellow else (white, yellow)
        pairs = [(left, plates[0]), (right, plates[-1])]
    else:
        pairs = [(yellow if "yellow" in text else white,
                  plates[-1] if "right plate" in text else plates[0])]
    def place_packet():
        boxes = [o for o in _parts(obs, .018, .052) if .032 < o.size[0] < .068
                 and .058 < o.size[1] < .115 and o.h < .05]
        if boxes:
            box = max(boxes, key=lambda o: len(o.points))
            side = -1 if "left" in text.partition("pudding")[2] else 1
            plate = pairs[0][1]
            goal = plate.xy + np.array([0., side*(plate.size.mean()/2+.057)])
            _carry(servo, box.xy, z+.018, box.yaw, goal, z+.208, z+.025)

    # Independent placements are easier low-to-high. A tall mug already
    # on the plate obstructs the wrist on its return to the low packet.
    packet = "pudding" in text
    mug_first = packet and "then" in text.partition("pudding")[0]
    if packet and not mug_first:
        place_packet()
    for i, (mug, plate) in enumerate(pairs):
        # One finger inside the cup, one outside. Keep the center offset
        # through transport so the cup base lands on the plate.
        for direction in (1., -1.):
            offset = np.array([direction * (mug.size.mean()/2 - .004), 0.])
            h = z + mug.h - .029
            # Clear standing mugs as well as the one already on a plate.
            tallest = max([o.h for o in rims] + [o.h+p.h for o, p in pairs[:i]])
            if _carry(servo, mug.xy+offset, h, np.pi/2, plate.xy+offset,
                      h+max(.112, tallest+.029), h+plate.h+.011):
                break
        if servo.done:
            return True
    if mug_first:
        place_packet()
    return True


def _book(obs, servo, text):
    books = [o for o in _parts(obs, .075, .16) if .012 < o.size[0] < .048 and .08 < o.size[1] < .2]
    dividers = [o for o in _parts(obs, .145, .22) if o.size[1] > .25]
    if not books or not dividers:
        return False
    b = max(books, key=lambda o: len(o.points))
    c = max(dividers, key=lambda o: len(o.points))
    # The divider splits the middle bay across its depth.
    side = 1 if "front" in text else -1
    goal = c.xy + np.array([side*c.size[0]/4, 0.])
    height = obs.table_z + b.h - .036
    _carry(servo, b.xy, height, b.yaw, goal, height+c.h+.04, height+c.h-.009, np.pi/2-b.yaw)
    return True


def _moka(obs, servo, text):
    from .bowls import locate
    from .fixtures import switch
    top = overhead(servo.env, obs)
    stove = locate(top)["stove"]
    # A tall narrow lid knob above a wider body and protruding handle.
    pots = [o for o in _parts(obs, .07, .17) if .009 < o.size[0] and o.size[1] < .026
            and o.h > .115 and np.ptp(o.points[:, 1]) > .065]
    count = 2 if "both" in text or "two" in text else 1
    if count == 1 and len(pots) > 1:
        if "left" in text:
            pots = [min(pots, key=lambda p: p.xy[1])]
        elif "right" in text:
            pots = [max(pots, key=lambda p: p.xy[1])]
    if len(pots) != count or not stove:
        return False
    power_on = re.search(r"\b(?:turn|switch)\s+(?:on|(?:the )?stove on)\b", text)
    if power_on and not switch(obs, servo):
        return False
    center = stove[0]
    pots.sort(key=lambda p: np.linalg.norm(p.xy-center[:2]))
    for i, pot in enumerate(pots):
        dest = center[:2] + np.array([.094*(i - (count-1)/2), 0.])
        h = .68*pot.h
        # The handle projects past the spout. Pinch its outer arch.
        ends = np.array([pot.points[:, 1].min(), pot.points[:, 1].max()]) - pot.xy[1]
        offset = np.array([0., np.sign(ends[np.argmax(abs(ends))])*.063])
        if not _carry(servo, pot.xy+offset, obs.table_z+h, np.pi/2, dest+offset,
                      obs.table_z+h+.22, center[2]+h+.01, retreat=offset):
            break
        if servo.done:
            break
    return True


def _microwave(obs, servo):
    """Approach a side-facing aperture by the mug handle, then sweep the door."""
    rims = _rims(obs)
    if not rims:
        return False
    mug = max(rims, key=_yellow)
    top = overhead(servo.env, obs)
    panels = [o for o in _parts(top, .10, .30) if .18 < o.h < .25]
    oven = next((o for o in panels if o.size[0] > .15 and o.size[1] > .25), None)
    door = next((o for o in panels if o.size[0] < .04 and o.size[1] > .18), None)
    if door is None or oven is None:
        return False
    hinge = door.points[np.argmax(door.points[:, 1]), :2]
    z = obs.table_z
    handle = mug.points[:, 1].min()
    if mug.xy[1]-handle < mug.size[1]/2+.012 or door.xy[1] >= oven.xy[1]:
        return False
    grasp = np.r_[mug.xy[0], handle+.01, z+.059]
    # Keep clear of the control panel opposite the hinge.
    front = oven.xy[1] - oven.size[0]/2
    center = oven.xy[0] + np.sign(hinge[0]-oven.xy[0])*.11*oven.size[1]
    insertion = np.r_[center, front+.025, grasp[2]+.052]

    def move(xyz, opening, phase, pitch=1.25, dwell=0):
        if servo.done:
            return
        pushing = phase == "push door"
        servo.move("right", xyz, opening, np.pi/2, phase, pitch=pitch, dwell=dwell,
                   tolerance=.03 if pushing else .006, limit=10 if pushing else 36)

    move(grasp+[0., -.06, .11], 1., "approach", dwell=14)
    move(grasp+[0., -.035, 0.], 1., "lower")
    move(grasp, 1., "straddle")
    move(grasp, 0., "grasp", dwell=10)
    move(grasp+[0., 0., .052], 0., "lift")
    if servo.done or servo.env.proprio()["right"].opening < .018:
        return True
    move(insertion-[0., .15, 0.], 0., "align")
    move(insertion, 0., "insert")
    move(insertion-[0., 0., .012], 1., "release", dwell=9)
    move(insertion-[0., .18, 0.], 1., "withdraw")
    move(insertion+[0., -.18, .18], 0., "lift", pitch=.4)
    # Follow a circular arc about the observed hinge, at 3/4 of the door span.
    arm = door.xy - hinge
    radius = np.linalg.norm(arm)*1.5
    angle = np.arctan2(arm[1], arm[0])
    for i, a in enumerate(np.linspace(angle-.35, .01, 13)):
        xy = hinge + radius*np.array([np.cos(a), np.sin(a)])
        if not i:
            move(np.r_[xy, z+door.h+.08], 0., "above door", pitch=0.)
        move(np.r_[xy, z+.168], 0., "push door", pitch=0.)
    return True


def handle(obs, servo, instruction: str) -> bool:
    text = instruction.lower()
    if "mug" in text and "plate" in text:
        return _cups(obs, servo, text)
    if "book" in text and ("caddy" in text or "compartment" in text):
        return _book(obs, servo, text)
    if "moka" in text and "stove" in text:
        return _moka(obs, servo, text)
    if all(k in text for k in ("mug", "yellow", "microwave", "close")):
        return _microwave(obs, servo)
    return False
