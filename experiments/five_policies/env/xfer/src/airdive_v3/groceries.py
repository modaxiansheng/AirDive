"""RGB-D package proposals, measured contact and placement into an open container.

Appearance rules distinguish common package types by shape and colour. There is
no template bank, stored object position, task identifier or demonstration.
"""
import re

import cv2
import numpy as np

from .view import overhead


def describe(height, size, colour, cap):
    r, g, b = colour
    cr, cg, cb = cap
    short, long = sorted(size)
    if min(size) > .11 and long < .26 and height > .085:
        return "basket"
    if short < .014 or long > .125:
        return None
    if height < .052:
        if b > r + 9:
            return "cream cheese"
        return "butter" if r > 1.4 * g and r > 90 else "chocolate pudding"
    if height < .100 and long > .043:
        return "alphabet soup" if cr > cg else "tomato sauce"
    if height < .125 and r > g * 1.5:
        return "bbq sauce"
    if cg > cr * 1.5 and cg > cb:
        return "salad dressing"
    if min(cr, cg, cb) > 75 and max(cap) - min(cap) < 20:
        return "ketchup"
    return "orange juice" if g > b * 1.5 else "milk"


def detect(obs):
    cam = obs.camera
    dz = cam.T[2, 3] - cam.depth - obs.table_z
    mask = (dz > .005) & (dz < .195)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    found = {}
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 100:
            continue
        v, u = np.where(labels == i)
        z = dz[v,u]
        height = np.quantile(z, .987)
        cap = z >= height - .006
        uv = np.c_[u, v] - cam.K[:2, 2]
        xy = (uv[:, ::-1] * cam.depth[v,u,None] / cam.K[0,0] + cam.T[:2,3])
        lo, hi = np.quantile(xy, [.013, .987], axis=0)
        size = hi-lo
        rgb = cam.rgb[v,u].astype(float)
        colour, lid = rgb.mean(axis=0), rgb[cap].mean(axis=0)
        name = describe(height, size, colour, lid)
        if not name:
            continue
        # Locate the neck/lid rather than the visible side. Use the full footprint
        # for cartons and the wide rim of a receptacle.
        if name in ("bbq sauce", "ketchup", "salad dressing", "alphabet soup", "tomato sauce"):
            lo, hi = np.quantile(xy[cap], [.02, .98], axis=0)
        centre = .5*(lo+hi)
        if name not in found or len(z) > found[name]["pixels"]:
            found[name] = dict(name=name, xy=centre, size=size, height=float(height),
                               pixels=len(z), color=colour.round().tolist())
    return found


def items(text):
    if "basket" not in text:
        return []
    s = re.sub(r"\b(?:soup can|alphabet soup can)\b", "alphabet soup", text.lower())
    return re.findall(r"alphabet soup|tomato sauce|cream cheese|butter|chocolate pudding|milk|orange juice|bbq sauce|barbecue sauce|ketchup|salad dressing", s.replace("barbecue sauce", "bbq sauce"))


def grasp_offset(obj, neighbours):
    """Slide along a thin box's long axis to clear nearby tall packages."""
    shift = np.zeros(2)
    axis = int(np.argmax(obj["size"]))
    if obj["height"] >= .052 or obj["size"][axis] < .066:
        return shift
    for other in sorted(neighbours, key=lambda x: np.linalg.norm(x["xy"] - obj["xy"])):
        delta = obj["xy"] - other["xy"]
        if other["height"] > .08 and abs(delta[axis]) < .058 and abs(delta[1-axis]) < .105:
            shift[axis] = .018 * (1 if delta[axis] >= 0 else -1)
            break
    return shift


def carry(servo, obj, basket, base, offset, attempt, neighbours):
    adjustment = grasp_offset(obj, neighbours)
    p = obj["xy"] + adjustment
    height = obj["height"]
    width = obj["size"]
    yaw = np.pi/2 if width[0] < .8*width[1] else 0.
    if obj["name"] in ("salad dressing", "ketchup", "bbq sauce"):
        yaw = 0.
    # Pinch tall cartons above the centre of mass. Descend less on a thin packet.
    pinch = max(.012, height * (.64 if height > .11 else .56)) - .003*attempt
    if height < .052:
        # A thin box seen on a raised surface needs room under the fingers.
        pinch = max(.012, height - .007) - .003*attempt
    if height > .125 and min(width) < .048:
        pinch = height * .54
    safe = max(.275, basket["height"] + pinch + .065)
    q = basket["xy"] + offset + adjustment
    def move(name, xy, h, opening, dwell=0, tol=.008, limit=38):
        servo.move("right", np.r_[xy, base+h], opening, yaw, name,
                   dwell=dwell, tolerance=tol, limit=limit)
    move("approach", p, max(.195, height+.08), 1.)
    move("lower", p, pinch, 1., tol=.004, limit=25)
    move("grasp", p, pinch, 0., 12, limit=16)
    move("test lift", p, pinch+.047, 0., 4)
    if servo.done:
        return True
    if servo.env.proprio()["right"].opening < .11:
        move("empty grip", p, height+.13, 1., 9)
        move("recover view", np.array([-.305, 0.]), .275, 1.)
        return False
    move("lift", p, safe, 0.)
    if servo.done:
        return True
    if servo.env.proprio()["right"].opening < .11:
        move("lost grip", p, safe, 1., 9)
        return False
    move("transport", q, safe, 0., tol=.006, limit=48)
    move("place", q, max(.175, basket["height"]+pinch+.014), 0., tol=.005)
    move("release", q, max(.175, basket["height"]+pinch+.014), 1., dwell=13)
    move("retract", q, safe+.03, 1., dwell=5)
    return True


def handle(obs, servo, instruction):
    goals = items(instruction)
    if not goals:
        return False
    top = overhead(servo.env, obs)
    candidates = detect(top)
    if any(n not in candidates for n in [*goals, "basket"]):
        return False
    box = candidates["basket"]
    for j, name in enumerate(goals):
        if servo.done:
            break
        offset = np.array([0., (j-(len(goals)-1)/2)*.066])
        for attempt in range(2):
            if name not in candidates:
                break
            ok = carry(servo, candidates[name], box, obs.table_z, offset, attempt, candidates.values())
            if servo.done or ok:
                break
            candidates = detect(overhead(servo.env, obs))
    return True
