"""Open a laptop: pinch the raised front edge of the lid, then carry it along the arc about the hinge fitted from depth.

The lid is the only thing on the table that is a tilted flat rectangle, level along its hinge, with free air below its high edge.
That is measured from depth. The model is asked only when two regions fit, and its verb is never used.
Never run in a simulator. The arc is reachable in the arm model; the grip on a thin lid is untested.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree

import contact5 as c
from contact5 import need, UP

VERB = r"\b(?:open|opens|opening|raise|raises|raising|lift|lifts|lifting|unfold|flip)\b"
NOUN = r"\b(?:laptop|laptops|notebook computer|notebook pc)\b"
OTHER = r"\b(?:close|closes|closing|shut|shuts|fold|put|puts|place|places|set|move|moves|transfer|carry|push|press|not|never|without|mouse|both)\b"
END = np.deg2rad(95.)               # past upright, so that the lid does not fall shut again
ENOUGH = np.deg2rad(60.)            # least final angle worth starting for: the screen can be read
INSERT = .025                       # depth of the pinch point behind the edge; the pads are 15 mm long, the palm starts at 63 mm


def select(text):
    s = c.words(text)
    return bool(re.search(NOUN, s) and re.search(VERB, s) and not re.search(OTHER, s))


@dataclass
class Lid:
    hinge: np.ndarray               # midpoint of the hinge line
    out: np.ndarray                 # horizontal unit vector from the hinge to the free edge
    along: np.ndarray               # unit vector along the hinge
    angle: float                    # above horizontal
    length: float                   # hinge to free edge
    width: float
    base: float                     # height of the body below the lid
    mask: np.ndarray
    fill: float

    def dir(self, a):
        return np.cos(a)*self.out+np.sin(a)*UP

    def normal(self, a):
        return -np.sin(a)*self.out+np.cos(a)*UP


def _normals(p, ok, k=2):
    n = np.zeros_like(p)
    good = np.zeros_like(ok)
    u, v = p[k:-k, 2*k:]-p[k:-k, :-2*k], p[2*k:, k:-k]-p[:-2*k, k:-k]
    w = np.cross(v, u)
    s = np.linalg.norm(w, axis=2)
    g = (ok[k:-k, 2*k:] & ok[k:-k, :-2*k] & ok[2*k:, k:-k] & ok[:-2*k, k:-k] & ok[k:-k, k:-k] & (s > 1e-12)
         & (np.linalg.norm(u, axis=2) < .06) & (np.linalg.norm(v, axis=2) < .06))
    w = w/np.maximum(s, 1e-12)[..., None]
    n[k:-k, k:-k] = w*np.where(w[..., 2:] < 0, -1., 1.)
    good[k:-k, k:-k] = g
    return n, good


def _fit(q):
    m = q.mean(0)
    n = np.linalg.svd(q-m, full_matrices=False)[2][2]
    return m, n*(1. if n[2] > 0 else -1.)


def _largest(mask):
    k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    if k < 2:
        return np.zeros_like(mask)
    return mask & (lab == 1+st[1:, 4].argmax())


def _measure(obs, p, ok, mask, m, n, log):
    tz = obs.table_z
    tilt = float(np.arccos(np.clip(n[2], -1, 1)))
    row = dict(pixels=int(mask.sum()), tilt_deg=float(np.rad2deg(tilt)))
    log.append(row)
    out = -np.r_[n[:2], 0.]/np.linalg.norm(n[:2])
    along = np.array([-out[1], out[0], 0.])
    S = np.cos(tilt)*out+np.sin(tilt)*UP
    q = p[mask]-m
    s, t = q @ S, q @ along
    s0, s1 = np.quantile(s, [.01, .99])
    t0, t1 = np.quantile(t, [.01, .99])
    L, W = float(s1-s0), float(t1-t0)
    rect = cv2.minAreaRect(np.stack([s, t], 1).astype(np.float32))
    skew = abs((rect[2]+45.) % 90.-45.)
    fill = float(cv2.contourArea(cv2.convexHull(np.stack([s, t], 1).astype(np.float32)))/max(1e-9, np.prod(rect[1])))
    low, high = (m+S*s0)[2]-tz, (m+S*s1)[2]-tz
    row.update(length=L, width=W, skew_deg=float(skew), fill=fill, low=float(low), high=float(high))
    # Sizes of anything called a laptop, down to a toy one. Its hinge lies on the body, at most a few centimetres up.
    if not (.10 < L < .36 and .13 < W < .48 and skew < 12 and fill > .80 and -.012 < low < .065 and high-low > .035):
        row["no"] = "shape"
        return None
    # Air below the free edge: the pixels just past it must show something clearly lower. The camera looks under the edge at a slant.
    edge = m+S*s1+along*np.linspace(t0+.1*W, t1-.1*W, 25)[:, None]
    e = c.pixel(obs.camera, edge)
    way = c.pixel(obs.camera, edge+.02*S)-e
    way /= np.linalg.norm(way, axis=1)[:, None]
    uv = np.rint(e[:, None]+way[:, None]*np.arange(4, 10)[None, :, None]).astype(int).reshape(-1, 2)
    h, w = ok.shape
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)]
    uv = uv[ok[uv[:, 1], uv[:, 0]]]
    row["past"] = len(uv)
    if len(uv) < 60:
        row["no"] = "edge not seen"
        return None
    row["drop"] = float(high+tz-np.median(p[uv[:, 1], uv[:, 0], 2]))
    if row["drop"] < .02:
        row["no"] = "no air below the edge"
        return None
    centre = m+S*s0+along*(t0+t1)/2
    f = p-centre
    a, b = f @ out, f @ along
    inside = ok & ~cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (a > .3*L) & (a < 1.02*L) & (np.abs(b) < .45*W)
    z = p[inside, 2]-tz
    z = z[(z > .004) & (z < high-.015)]
    base = float(np.quantile(z, .8)) if len(z) >= 20 else max(.02, float(low))
    row.update(base=base, base_seen=len(z))
    return Lid(centre, out, along, tilt, L, W, base, mask, fill)


def find(obs, log):
    """Every region that fits the description above. log lists all flat regions that were looked at and why they fell out."""
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    n, good = _normals(p, ok)
    live = ok & (z > .008) & (z < .36)
    tilt = np.arccos(np.clip(n[..., 2], -1, 1))
    seed = live & good & (tilt > np.deg2rad(7)) & (tilt < np.deg2rad(78))
    rng, found = np.random.default_rng(0), []
    for _ in range(6):
        idx = np.argwhere(seed)
        if len(idx) < 250:
            break
        P, N = p[seed], n[seed]
        pick = rng.integers(len(P), size=160)
        votes = (np.abs(np.einsum("nd,kd->kn", P, N[pick])-(P[pick]*N[pick]).sum(1)[:, None]) < .005) & (N[pick] @ N.T > .97)
        k = votes.sum(1).argmax()
        mask = np.zeros_like(seed)
        mask[tuple(idx[votes[k]].T)] = True
        mask = _largest(mask)
        if mask.sum() < 200:
            seed[tuple(idx[votes[k]].T)] = False
            continue
        for tol in (.006, .005, .005):
            m, v = _fit(p[mask])
            mask = _largest(live & (np.abs((p-m) @ v) < tol))
        seed &= ~cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        seed[tuple(idx[votes[k]].T)] = False
        if mask.sum() < 250 or np.hypot(*v[:2]) < .1:
            continue
        q = _measure(obs, p, ok, mask, m, v, log)
        if q is not None:
            found.append(q)
    return found


def _overlap(mask, box):
    if box is None:
        return 0.
    h, w = mask.shape
    x0, y0, x1, y1 = np.asarray(box)*[w, h, w, h]/1000
    y, x = np.nonzero(mask)
    return float(np.mean((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)))


def scene(obs, lid):
    """Trees of everything that must not be touched: the whole scene for the free part, all but the laptop for the contact."""
    p, ok = c.cloud(obs)
    use = ok & (p[..., 2] > obs.table_z+.006) & ~c.own_hands(obs, p)
    f = p-lid.hinge
    # The camera looks at the lid from above, so its rim and the hinge zone show up as loose pixels around the footprint.
    own = lid.mask | ((f @ lid.out > -.03) & (f @ lid.out < lid.length+.01) & (np.abs(f @ lid.along) < lid.width/2+.012) & (f[..., 2] < lid.length))
    rest = p[use & ~own]
    return cKDTree(p[use]) if use.any() else None, cKDTree(rest) if len(rest) else None


def floor(obs, lid, x, margin=.004):
    """True where a point is above the table, or above the laptop body when it is over it."""
    f = x-lid.hinge
    over = (f @ lid.out > -.02) & (f @ lid.out < lid.length+.005) & (np.abs(f @ lid.along) < lid.width/2+.005)
    return x[..., 2] > obs.table_z+margin+np.where(over, lid.base, 0.)


def plan(obs, lid, state, hands, log):
    """Hand, pinch place and wrist for the whole arc. All must pass before the first command."""
    whole, rest = scene(obs, lid)
    n = max(2, int(np.ceil((END-lid.angle)/np.deg2rad(9))))
    ang = np.linspace(lid.angle, END, n+1)
    below = (lid.length-INSERT)*np.sin(lid.angle)+lid.hinge[2]-obs.table_z-lid.base
    gap = float(np.clip(2*(below-.012), 0., .046))
    log.update(below=float(below), gap=gap, angles_deg=np.rad2deg(ang).tolist(), tried=0, reasons={})
    need(gap >= .022, "no room for a finger below the edge")
    outline = c.body(gap)
    best, t0 = None, perf_counter()
    side = max(0., lid.width/2-.035)
    shifts = sorted({0., .5*side, -.5*side, side, -side}, key=abs)

    def no(reason):
        log["reasons"][reason] = log["reasons"].get(reason, 0)+1

    for hand in hands:
        p0, R0, q0 = state[hand]
        for swing in np.deg2rad([0., 20., -20., 40., -40., 60., -60.]):
            if best is not None and perf_counter()-t0 > 2.:
                break               # the first motion must stay early; without any arc the search goes on
            for steep in (0., .1, .2, .35):
                grips = []
                for a in ang:
                    # Steeper than the lid at first, along the lid once it stands: the palm keeps clear of the body and the arm stays above.
                    e = a+steep*(1-(a-lid.angle)/(END-lid.angle))
                    x = -(np.cos(swing)*lid.dir(e)+np.sin(swing)*lid.along)
                    grips.append((x, lid.normal(e)))
                for half in (1., -1.):
                    R = np.stack([c.axes(x, half*y) for x, y in grips])
                    for shift in shifts:
                        log["tried"] += 1
                        P = np.stack([lid.hinge+lid.along*shift+(lid.length-INSERT)*lid.dir(a)-.004*lid.normal(a) for a in ang])
                        pre = P[0]-.075*R[0][:, 0]
                        x = np.einsum("nij,bj->nbi", R[:1], outline)+P[0]
                        if not floor(obs, lid, x).all():
                            no("fingers touch the body or the table")
                            continue
                        x = np.einsum("nij,bj->nbi", R[:1], outline)+pre
                        if not floor(obs, lid, x).all():
                            no("no straight way in")
                            continue
                        q, good = c.solve(hand, np.r_[pre[None], P], np.r_[R[:1], R], obs.table_z)
                        k = int(np.argmin(np.r_[good.any(1), False]))-1      # arc poses reached in a row
                        while k >= 1 and ang[k-1] >= ENOUGH and c.path(q[:k+1], good[:k+1]) is None:
                            k -= 1
                        if k < 2 or ang[k-1] < ENOUGH:
                            no("arc out of reach")
                            continue
                        if c.clear(np.r_[pre[None], P[:k]], np.r_[R[:1], R[:k]], outline, rest, .010) < 0:
                            no("something beside the laptop is in the way")
                            continue
                        cost, _ = c.path(q[:k+1], good[:k+1])
                        toward = P[0][:2]-c.robot().hands[hand].centre[:2]
                        turn = 1-float(toward @ R[0][:2, 0])/max(1e-6, np.linalg.norm(toward)*np.linalg.norm(R[0][:2, 0]))
                        value = -3*(ang[k-1]-lid.angle)+cost+turn+4*abs(shift)+.5*abs(swing)+steep
                        if best is None or value < best["value"]:
                            for via in ([], [pre+.09*UP+.02*lid.out]):
                                stops, bad, a, Ra = [], False, p0, R0
                                for b, Rb in [(v, R[0]) for v in via]+[(pre, R[0])]:
                                    X, Y = c.line(a, Ra, b, Rb)
                                    if (c.solve(hand, X, Y, obs.table_z)[1].any(1).all() and c.clear(X, Y, outline, whole, .012) > 0
                                            and (np.einsum("nij,bj->nbi", Y, outline)+X[:, None])[..., 2].min() > obs.table_z+.004):
                                        stops += list(zip(X, Y))
                                        a, Ra = b, Rb
                                    else:
                                        bad = True
                                        break
                                if not bad:
                                    break
                            if bad:
                                no("no free way to the front of the lid")
                                continue
                            best = dict(value=float(value), hand=hand, P=P[:k], R=R[:k], ang=ang[:k], stops=stops, gap=gap, pre=pre,
                                        note=dict(hand=hand, swing_deg=float(np.rad2deg(swing)), steep=steep, shift=float(shift),
                                                  final_deg=float(np.rad2deg(ang[k-1])), joint_cost=float(cost)))
            if best is not None and best["hand"] == hand and best["ang"][-1] >= END-1e-6 and abs(swing) > 0:
                break               # smaller swings come first
    need(best is not None, "no reachable arc: "+(max(log["reasons"], key=log["reasons"].get) if log["reasons"] else "none"))
    log["choice"] = best["note"]
    return best


def attempt(env, obs, move, detail, plans, planner, look):
    seen = []
    detail["regions"] = seen
    found = find(obs, seen)
    need(found, "no tilted lid with air below its edge")
    if len(found) > 1:
        box = c.ask(planner, obs, obs.instruction, plans, move.tracked, env) if look == 0 else None
        found.sort(key=lambda q: (-round(_overlap(q.mask, box), 1), -q.length*q.width))
        need(box is None or _overlap(found[0].mask, box) > .5, "the model box holds none of the lids")
        need(box is not None or found[0].length*found[0].width > 1.5*found[1].length*found[1].width, "two lids")
    q = found[0]
    detail["lid"] = dict(hinge=q.hinge.tolist(), out=q.out.tolist(), angle_deg=float(np.rad2deg(q.angle)), length=q.length, width=q.width, base=q.base)
    arm = c.named_arm(obs.instruction)
    state = {h: move.state(h)[:2]+(None,) for h in c.HANDS}
    best = plan(obs, q, state, [arm] if arm else list(c.HANDS), detail)
    hand, P, R, wide = best["hand"], best["P"], best["R"], c.command(best["gap"])
    for i, (x, r) in enumerate(best["stops"]):
        move.go(hand, x, r, wide, "approach", tolerance=.02 if i+1 < len(best["stops"]) else .006, allow=.03)
    move.go(hand, P[0], R[0], wide, "edge", tolerance=.004, allow=.012)
    width = move.go(hand, P[0], R[0], 0., "grasp", dwell=3)
    if move.done:
        return True
    if width < .02:                 # below 2 mm there is nothing between the pads
        move.go(hand, P[0], R[0], wide, "release", dwell=2)
        move.go(hand, best["pre"], R[0], wide, "retract", allow=.05)
        raise Missed("nothing between the pads")
    detail["grip_mm"] = 90*width
    for x, r, a in zip(P[1:], R[1:], best["ang"][1:]):
        width = move.go(hand, x, r, 0., "open", tolerance=.010, allow=.03)
        if move.done:
            return True
        detail["reached_deg"] = float(np.rad2deg(a))
        if width < .02:
            # The lid slid out. The hand is above and behind the edge now, so it leaves upwards before the next look.
            move.go(hand, x-.06*r[:, 0]+.05*q.out, r, 0., "retract", allow=.05)
            raise Missed("lid lost at %.0f deg" % np.rad2deg(a))
    detail["held"] = True           # keep holding: letting go could drop the lid
    return True


class Missed(c.PlanningError):
    pass


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"] = []
        frame = obs
        for look in range(2):
            if look:
                frame = env.observe()
            if save_frame:
                save_frame(look, frame)
            d = {}
            detail["looks"].append(d)
            try:
                if attempt(env, frame, move, d, plans, planner, look):
                    return
            except Missed as e:
                d["missed"] = str(e)
        raise c.PlanningError(detail["looks"][-1].get("missed", "not opened"))
    return c.session(env, obs, obs.instruction, "lid", run)
