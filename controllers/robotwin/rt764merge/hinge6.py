"""Side-hinged door: second opinion on the handle from depth alone, and an arc that is corrected by the measured hand path.

The installed route (mechanism.execute) asks the model for a handle box and compares it with the strongest bright ridge of the image.
It stays first and unchanged. Only when it refuses before any command, this module looks for the handle in depth:
one upright bar that stands off an upright face towards the robot. Exactly one such bar must exist. The model box is not needed for that.
The face hides the hinge depth. While the bar is held, the measured pinch path is itself a piece of the true circle, so centre and radius are
refitted after every step, with the seen hinge as prior.

Inputs: RGB-D, calibration, measured arm state, sentence, public robot files. No simulator state, no task name, no seed.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import math
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

from airdive.planner import PlanningError

TIP = .008              # the pads end this far beyond the pinch point (link7/link8.STL)
FREE = .005             # air kept between pad ends and face, as in metric.py (offset .013 = TIP+FREE)
REACH = .59             # same limit as mechanism.plan
APART = .120            # same distance to the other hand as mechanism.plan
STEP = math.radians(7.5)
ENOUGH = math.radians(65.)      # least opening worth starting for
_base = {}


def need(ok, why):
    if not ok:
        raise PlanningError(why)


@dataclass
class Door:
    grip: np.ndarray
    hinge: np.ndarray           # on the seen face
    normal: np.ndarray          # horizontal, into the face
    along: np.ndarray           # horizontal, from hinge to handle
    radius: float
    relief: float
    samples: int
    axis_width: float
    pixel: tuple


def points(cam):
    v, u = np.indices(cam.depth.shape)
    rays = np.stack([u, v, np.ones_like(u)], 2) @ (cam.T[:3, :3] @ np.linalg.inv(cam.K)).T
    depth = np.asarray(cam.depth, float)
    ok = np.isfinite(depth) & (depth > .05) & (depth < 2.)
    return np.where(ok, depth, 0.)[..., None]*rays+cam.T[:3, 3], ok


def faces(xyz, ok, table, log):
    """Upright planes facing the robot: (normal into the face, offset, pixels). Largest first, no part used twice."""
    k = 2
    n = np.zeros_like(xyz)
    good = np.zeros_like(ok)
    a, b = xyz[k:-k, 2*k:]-xyz[k:-k, :-2*k], xyz[2*k:, k:-k]-xyz[:-2*k, k:-k]
    w = np.cross(b, a)
    s = np.linalg.norm(w, axis=2)
    g = ok[k:-k, 2*k:] & ok[k:-k, :-2*k] & ok[2*k:, k:-k] & ok[:-2*k, k:-k] & (s > 1e-12) & (np.linalg.norm(a, axis=2) < .05) & (np.linalg.norm(b, axis=2) < .05)
    w = w/np.maximum(s, 1e-12)[..., None]
    n[k:-k, k:-k] = w*np.where(w[..., 1:2] < 0, -1., 1.)
    good[k:-k, k:-k] = g
    h = xyz[..., 2]-table
    live = ok & (h > .009) & (h < .40)
    seed = live & good & (np.abs(n[..., 2]) < .2) & (n[..., 1] > .80)
    rng, out = np.random.default_rng(0), []
    for _ in range(4):
        idx = np.argwhere(seed)
        if len(idx) < 600:
            break
        P, N = xyz[seed], n[seed]
        pick = rng.integers(len(P), size=120)
        votes = (np.abs(np.einsum("nd,kd->kn", P[:, :2], N[pick][:, :2])-(P[pick][:, :2]*N[pick][:, :2]).sum(1)[:, None]) < .005) & (N[pick] @ N.T > .97)
        m = votes[votes.sum(1).argmax()]
        for _ in range(3):
            c = P[m][:, :2].mean(0)
            v = np.linalg.svd(P[m][:, :2]-c, full_matrices=False)[2][1]
            v = v*np.sign(v[1])
            m = np.abs((P[:, :2]-c) @ v) < .004
            if m.sum() < 400:
                break
        seed[tuple(idx[m].T)] = False
        if m.sum() < 400:
            continue
        normal = np.array([v[0], v[1], 0.])
        q = P[m]
        t = np.array([v[1], -v[0]])
        wide, tall = np.ptp(np.quantile(q[:, :2] @ t, [.01, .99])), np.ptp(np.quantile(q[:, 2], [.01, .99]))
        row = dict(pixels=int(m.sum()), wide=float(wide), tall=float(tall), normal=normal[:2].round(3).tolist())
        log.append(row)
        if wide < .13 or tall < .06 or normal[1] < .90:
            row["no"] = "not a door front"
            continue
        out.append((normal, float(c @ v), row))
    return out, live


def bars(xyz, live, normal, offset, table, row):
    """Upright bars in front of one face, each with the hinge on its far side."""
    t = np.array([normal[1], -normal[0], 0.])
    relief = offset-xyz @ normal
    on = live & (np.abs(relief) < .007)
    region = live & (relief > .009) & (relief < .065)
    count, lab, st, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    out = []
    side = xyz @ t
    for k in range(1, count):
        if st[k, 4] < 20:
            continue
        m = lab == k
        q = xyz[m]
        tall, wide = np.ptp(q[:, 2]), np.ptp(q @ t)
        if tall < .050 or wide > .043 or tall < 2.5*wide:
            continue
        note = dict(pixels=int(m.sum()), tall=float(tall), wide=float(wide), at=[int(np.median(np.nonzero(m)[1])), int(np.median(np.nonzero(m)[0]))])
        row.setdefault("bars", []).append(note)
        r = relief[m]
        # A bowed bar stands off most in one part. It is gripped there, so that is where the room behind it must be measured.
        top = float(np.quantile(r, .95))
        part = r > top-.0025
        z = np.median(q[part, 2])
        near = np.abs(q[:, 2]-z) < .012
        room = float(np.median(r[near & (r > top-.007)]))
        note.update(room=room)
        span = float(np.ptp((q @ t)[near & (r > top-.007)]))
        if not .003 < span < .030:
            note["no"] = "bar width"
            continue
        if room < TIP+FREE:
            note["no"] = "no room behind the bar"
            continue
        middle = float(np.median((q @ t)[near & (r > top-.007)]))
        # Contiguous face to both sides at this height. The hinge is on the longer one.
        band = on & (np.abs(xyz[..., 2]-z) < .036)
        reach = {}
        for s in (-1., 1.):
            d = s*(side[band]-middle)
            hist = np.histogram(d, np.arange(.026, .40, .004))[0]
            gap = np.where(np.convolve((hist < 2).astype(int), np.ones(3, int), "valid") == 3)[0]
            reach[s] = float(.026+.004*gap[0]) if len(gap) else None
        note["reach"] = [reach[-1.], reach[1.]]
        if None in reach.values() or max(reach.values()) < 1.5*min(reach.values()):
            note["no"] = "hinge side not clear"
            continue
        s = max(reach, key=reach.get)
        radius = reach[s]
        if not .100 < radius < .315:
            note["no"] = "door width"
            continue
        base = np.array([0., 0., z])
        grip = (offset-room+min(.004, room-TIP-FREE))*normal+middle*t+base
        hinge = offset*normal+(middle+s*radius)*t+base
        # Free swing: seen things in front of the face, inside the circle the door sweeps.
        ob = xyz[live & ~m & (relief > .011) & (xyz[..., 2] > table+.021) & (xyz[..., 2] < z+.095)]
        a, f = (ob-hinge) @ (-s*t), (hinge-ob) @ normal
        block = (a > -.012) & (np.hypot(a, f) < radius+.034)
        note["blocked"] = int(block.sum())
        if block.sum() > 3:
            note["no"] = "something in the way of the door"
            continue
        out.append(Door(grip, hinge, normal, -s*t, radius, room, int(m.sum()), span, tuple(note["at"])))
    return out


def find(frame, log):
    cam = frame.camera
    need(cam.depth is not None and cam.depth.shape == cam.rgb.shape[:2], "no aligned depth")
    xyz, ok = points(cam)
    fronts, live = faces(xyz, ok, frame.table_z, log)
    found = [d for n, c, row in fronts for d in bars(xyz, live, n, c, frame.table_z, row)]
    need(found, "no upright handle in depth")
    need(len(found) == 1, "several upright handles in depth")
    return found[0]


def pose(door, centre, radius, phi, start):
    """Handle place and approach azimuth when the door is open by phi. start is the angle of the closed handle seen from the centre."""
    turn = -1. if np.cross(door.along[:2], -door.normal[:2]) < 0 else 1.     # sense in which the handle moves towards the robot
    a = start+turn*phi
    az = math.atan2(door.normal[1], door.normal[0])+turn*phi
    return np.r_[centre+radius*np.array([math.cos(a), math.sin(a)]), door.grip[2]], az


def circle(door, held, sigma=.003, prior=.012):
    """Centre and radius from the seen hinge and the measured pinch path. Plain least squares, no history beyond this pull."""
    h0 = door.hinge[:2]
    r0 = float(np.linalg.norm(door.grip[:2]-h0))
    q = np.asarray(held)[:, :2]
    f = lambda v: np.r_[(np.hypot(*(q-v[:2]).T)-v[2])/sigma, (v[:2]-h0)/prior, (v[2]-r0)/prior]
    v = least_squares(f, [*h0, r0]).x
    return v[:2], float(v[2])


def opened(door, centre, p):
    """Door angle that belongs to a measured hand place."""
    a, b = door.grip[:2]-centre, np.asarray(p)[:2]-centre
    turn = -1. if np.cross(door.along[:2], -door.normal[:2]) < 0 else 1.
    return turn*math.atan2(a[0]*b[1]-a[1]*b[0], a @ b)


def plan(frame, hand, door, geometry):
    from reach620 import Target
    start = frame.arms[hand].xyz
    other = frame.arms["right" if hand == "left" else "left"].xyz
    az = math.atan2(door.normal[1], door.normal[0])
    centre, radius = circle(door, [door.grip])
    a0 = math.atan2(*(door.grip[:2]-centre)[::-1])
    aim = door.grip-.064*door.normal
    n = max(1, int(np.ceil(np.linalg.norm(aim-start)/.130)))
    fixed = [("ready", start+(aim-start)*i/n, az) for i in range(1, n)]+[("approach", aim, az), ("touch", door.grip, az)]
    margins = []

    def reach(p, az):
        if np.linalg.norm(p-other) < APART or np.linalg.norm(p-start) > REACH:
            return False
        r = geometry.verify(hand, Target(p, az), np.pi/2, az)
        if not (r and r["clear"]):
            return False
        margins.append(float(min(r["margins"])))
        return True
    if not all(reach(p, a) for _, p, a in fixed):
        return None
    phi = 0.
    while phi+STEP < math.pi/2+1e-6 and reach(*pose(door, centre, radius, phi+STEP, a0)):
        phi += STEP
    return (fixed, phi, min(margins), reach) if phi >= ENOUGH else None


def execute(frame, servo, detail, first):
    """Runs after the installed route refused without a command. first is its reason."""
    t0 = perf_counter()
    note = detail["hinge6"] = dict(first=first, faces=[])
    import door as words, prepare
    arm = words.language(frame.instruction)
    need(arm is not None, first)
    door = find(frame, note["faces"])
    if "RTROOT" not in os.environ:
        os.environ["RTROOT"] = os.environ["ROBOTWIN_ROOT"]
    geometry = prepare.geometry()
    tries = [(p[1], p[2], hand, p) for hand in (("left", "right") if arm == "free" else (arm,)) for p in [plan(frame, hand, door, geometry)] if p]
    need(tries, "no arm with complete reach")
    _, margin, hand, (fixed, last, _, reach) = max(tries, key=lambda x: (round(x[0], 3), x[1]))
    detail.update(handle=door.grip.tolist(), hinge=door.hinge.tolist(), radius_m=door.radius, relief_m=door.relief, arm=hand,
                  minimum_ik_margin=margin, apertures=[])
    note.update(pixel=door.pixel, reach_deg=math.degrees(last), plan_ms=(perf_counter()-t0)*1000, angles=[])

    def move(phase, goal, az, opening, dwell=1):
        servo.lean[hand] = (np.pi/2, az)
        servo.move(hand, goal, opening, az, phase, dwell=dwell, tolerance=.005)
        state = servo.env.proprio()[hand]
        detail["apertures"].append([phase, float(state.opening)])
        return state
    for phase, p, az in fixed:
        if servo.done:
            return detail
        state = move(phase, p, az, 1.)
        need(servo.done or np.linalg.norm(state.xyz-p) < .012, "handle not reached")
    if not servo.done:
        state = move("grasp", p, az, 0., 3)
        need(servo.done or .025 < state.opening < .95, "unverified gripper contact")
    held, stuck, phi = [np.array(state.xyz)], 0, 0.
    while not servo.done and phi < last-1e-6 and stuck < 3:
        centre, radius = circle(door, held)
        a0 = math.atan2(*(door.grip[:2]-centre)[::-1])
        now = opened(door, centre, held[-1])
        phi = min(last, max(now, 0.)+STEP)
        goal, az = pose(door, centre, radius, phi, a0)
        if not reach(goal, az):
            break
        state = move("pull", goal, az, 0.)
        if servo.done:
            break
        need(.025 < state.opening < .95, "unverified gripper contact")
        got = opened(door, centre, state.xyz)
        note["angles"].append([round(math.degrees(phi), 1), round(math.degrees(got), 1), round(float(centre[0]), 4), round(float(centre[1]), 4), round(radius, 4)])
        stuck = 0 if got > now+math.radians(1.) else stuck+1
        need(np.linalg.norm(state.xyz-goal) < .030, "handle trajectory deviated")
        held.append(np.array(state.xyz))
    if not servo.done:
        move("release", servo.env.proprio()[hand].xyz, az, 1., 2)
    return detail


def install():
    """compose559 looks mechanism.execute up at every call, so replacing the attribute is enough."""
    import mechanism
    if _base:
        return
    _base["execute"] = old = mechanism.execute

    def both(frame, servo, detail, source):
        try:
            return old(frame, servo, detail, source)
        except PlanningError as e:
            if servo.log or servo.done or servo.env.steps:
                raise
            return execute(frame, servo, detail, str(e))
    mechanism.execute = both
