"""Resolve visually ambiguous packages by shape when the colour pass abstains."""
import cv2
import numpy as np

from airdive_v3 import groceries as base


def classify(height, width, cap):
    short, long = sorted(width)
    if .058 < long < .10 and .032 < short < .055 and height < .047:
        if short > .044:
            return "chocolate pudding"
        if long < .077:
            return "butter"
        return "cream cheese"
    r, g, b = cap
    if .128 < height < .17 and .028 < short < .046 and .045 < long < .072:
        if (min(cap) > 75 and max(cap) - min(cap) < 20) or b > max(r,g) + 25:
            return "ketchup"
        if max(r,g) > b + 25:
            return "salad dressing"
    return None


def substitutes(obs):
    cam = obs.camera
    dz = cam.T[2, 3] - cam.depth - obs.table_z
    visible = (dz > .005) & (dz < .195)
    n, regions, boxes, _ = cv2.connectedComponentsWithStats(np.uint8(visible))
    for k in range(1, n):
        if boxes[k, 4] < 100:
            continue
        v, u = np.where(regions == k)
        z = dz[v,u]
        height = np.quantile(z, .987)
        cap = z >= height-.006
        ray = (np.c_[u,v] - cam.K[:2,2]) / cam.K[0,0]
        xy = ray[:,::-1] * cam.depth[v,u,None] + cam.T[:2,3]
        lo, hi = np.quantile(xy, [.013, .987], axis=0)
        width = hi-lo
        name = classify(height, width, cam.rgb[v[cap], u[cap]].mean(axis=0))
        if name is not None:
            lo, hi = np.quantile(xy[cap], [.02, .98], axis=0)
            yield dict(name=name, height=height, size=width, xy=(lo+hi)/2)


def handle(obs, servo, instruction):
    goals = base.items(instruction)
    if not goals:
        return False
    if base.handle(obs, servo, instruction):
        return True
    frame = base.overhead(servo.env, obs)
    objects = base.detect(frame)
    for p in substitutes(frame):
        objects[p["name"]] = p
    if any(n not in objects for n in [*goals, "basket"]):
        return False
    # One visual proposal must not satisfy two names after a colour change.
    for i, name in enumerate(goals):
        if any(np.linalg.norm(objects[name]["xy"]-objects[n]["xy"]) < .02 for n in goals[:i]):
            return False
    for i, name in enumerate(goals):
        if servo.done:
            break
        offset = np.array([0., (i-(len(goals)-1)/2)*.066])
        for attempt in range(2):
            if base.carry(servo, objects[name], objects["basket"], obs.table_z,
                          offset, attempt, objects.values()):
                break
    return True
