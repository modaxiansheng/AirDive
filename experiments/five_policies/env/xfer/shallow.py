"""Placement into an open, shallow tray from the calibrated wrist-clear view."""
import re

import cv2
import numpy as np
from airdive_v3 import bowls, groceries, view
from airdive_transfer.groceries import substitutes


def source(instruction):
    text = " ".join(instruction.lower().strip(" .").split())
    m = re.fullmatch(r"(?:pick up|take) the ([a-z ]+) and (?:put|place) it (?:in|into) the tray", text)
    if not m:
        return None
    name = m[1]
    bowl = re.fullmatch(r"(?:black )?bowl on the (left|right)", name)
    if bowl:
        return "bowl", bowl[1]
    name = name.replace("barbecue sauce", "bbq sauce")
    if groceries.items(name + " basket") == [name]:
        return name, None
    return None


def locate(obs):
    """Require a raised rim, a low inner floor and an empty central patch."""
    cam = obs.camera
    d = cam.depth
    if not np.isfinite(obs.table_z) or not np.isfinite(cam.T).all() or not np.isfinite(cam.K).all():
        return None
    if not np.allclose(cam.T[:3, :3], [[0,1,0],[1,0,0],[0,0,-1]], atol=1e-5):
        return None
    if min(cam.K[0,0], cam.K[1,1]) <= 0:
        return None
    dz = cam.T[2,3] - d - obs.table_z
    mask = np.isfinite(d) & (d > 0) & (dz > .005) & (dz < .195)
    proposals = []
    for v,u in bowls._components(mask, minimum=900):
        xy = ((np.c_[u,v] - cam.K[:2,2]) / np.diag(cam.K)[:2])[:,::-1] * d[v,u,None] + cam.T[:2,3]
        lo,hi = np.quantile(xy,[.013,.987],axis=0)
        sizes = hi-lo
        small,big = sorted(sizes)
        if not (.13 < small < .23 and .21 < big < .37 and big > small*1.25):
            continue
        centre = (lo+hi)/2
        z = dz[v,u]
        rel = abs(xy-centre) / sizes
        core = z[(rel < .32).all(axis=1)]
        rim = z[(rel > .42).any(axis=1)]
        if len(core)<.22*len(z) or len(rim)<.12*len(z):
            continue
        floor,height = np.median(core),np.quantile(rim,.95)
        if not (.006 < floor < .048 and .024 < height-floor < .11):
            continue
        if np.quantile(core,.985) > floor + .008 or np.mean(rim > floor+.018)<.15:
            continue
        proposals.append(dict(xy=centre, size=sizes, height=float(height), floor=float(floor)))
    if len(proposals) == 1:
        return proposals[0]


def package(obs, name):
    candidates = groceries.detect(obs)
    for item in substitutes(obs):
        if item["name"] not in candidates:
            candidates[item["name"]] = item
    p = candidates.get(name)
    if p is not None and min(p["size"]) < .083 and max(p["size"]) < .119:
        return p, list(candidates.values())


def handle(obs, servo, goal, events):
    y = obs.arms['right'].xyz[1]
    servo.move('right', np.r_[-.315,y,obs.table_z+.29], 1.,0.,'uncover',limit=20,tolerance=.015)
    name,side = goal
    for attempt in range(2):
        if servo.done:
            return True
        top = view.overhead(servo.env,obs)
        tray = locate(top)
        if tray is None:
            events.append(dict(reject="no unique empty tray"))
            return False
        event = dict(target=tray['xy'].tolist(), rim=tray['height'], floor=tray['floor'], source=name)
        events.append(event)
        if side:
            choices = sorted(bowls.locate(top)['bowl'], key=lambda p:p[1])
            if len(choices)!=2 or choices[1][1]-choices[0][1]<.10:
                event.update(reject="ambiguous bowl pair")
                return False
            obj = choices[0 if side=="left" else -1]
            event.update(side=side, pick=obj[:2].tolist())
            dst = np.r_[tray['xy'],obs.table_z+tray['floor']]
            bowls.transfer(servo, obj, dst, yaw=np.pi/2)
            return True
        found = package(top,name)
        if not found:
            event.update(reject="no package")
            return False
        obj,neighbors = found
        if np.all(abs(obj['xy']-tray['xy'])<=tray['size']/2+.01):
            event.update(reject="not separated")
            return False
        event.update(pick=obj['xy'].tolist())
        if groceries.carry(servo,obj,tray,obs.table_z,np.zeros(2),attempt,neighbors):
            return True
    return False
