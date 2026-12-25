"""Empty a small open container into a larger one: pinch its rim, lift, carry, tilt past horizontal, shake, keep holding.

If the hand on the container's side cannot bring it to the receiver, it first sets it down near the middle and the other hand
takes over after a new look. Container and receiver are measured from depth. The model is asked only to tell two containers apart,
and its verb is never used. Never run in a simulator: grip strength and where the contents fall are untested.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import re

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

import contact5 as c
from contact5 import need, UP

VERB = r"\b(?:pour|pours|pouring|dump|dumps|dumping|tip out|empty (?:it|its|the|all|out|contents|everything))\b"
NOUN = r"\b(?:\w*bin|\w*bins|trash ?can|garbage ?can|(?:trash|waste|garbage|rubbish) (?:holder|container|basket|bucket))\b"
OTHER = r"\b(?:put|place|places|not|never|without|both|bottle|bottles)\b"
DEEP = .022                         # pinch point below the rim; the pads end 8 mm further down
GAP = .046                          # opening around the wall
CLEAR = .28                         # container centre above the table while pouring. TASK value: the public check wants it above 1.0 m.
TILT = np.deg2rad([115., 130., 145.])       # past horizontal by at least 25 degrees, so that loose contents roll out


def select(text):
    s = c.words(text)
    return bool(re.search(VERB, s) and re.search(NOUN, s) and not re.search(OTHER, s))


@dataclass
class Bin:
    xy: np.ndarray                  # centre of the rim rectangle
    top: float                      # rim height, world
    corners: np.ndarray             # rim rectangle, 4x2
    hull: np.ndarray
    rim: np.ndarray                 # measured rim points
    inner: np.ndarray               # points seen through the opening
    mask: np.ndarray
    size: tuple

    def moved(self, xy):
        d = np.asarray(xy)-self.xy
        three = np.r_[d, 0.]
        return Bin(self.xy+d, self.top, self.corners+d, self.hull+d.astype(np.float32), self.rim+three, self.inner+three, self.mask, self.size)


def within(corners, xy):
    """Distance to the border of a convex outline, positive inside."""
    e = ConvexHull(np.asarray(corners, float).reshape(-1, 2)).equations
    return -(np.asarray(xy, float).reshape(-1, 2) @ e[:, :2].T+e[:, 2]).max(1)


def bins(obs, log):
    """Free-standing things on the table with a closed rim and something lower visible inside it."""
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    live = ok & (z > .012) & (z < .26)
    live &= ~c.own_hands(obs, p)
    n, lab, st, _ = cv2.connectedComponentsWithStats(live.astype(np.uint8))
    out = []
    for k in range(1, n):
        if st[k, 4] < 150:
            continue
        m = lab == k
        top = float(np.quantile(p[m, 2], .985))
        rim = p[m & (p[..., 2] > top-.012)]
        row = dict(pixels=int(st[k, 4]), height=top-obs.table_z)
        log.append(row)
        if len(rim) < 25 or not .05 < row["height"] < .24:
            row["no"] = "height"
            continue
        hull = cv2.convexHull(rim[:, :2].astype(np.float32))
        rect = cv2.minAreaRect(hull)
        size = tuple(sorted(map(float, rect[1])))
        x, y, dx, dy, _ = st[k]
        cut = bool(y+dy >= ok.shape[0]-1 or x <= 1 or x+dx >= ok.shape[1]-1)
        centre, corners = np.array(rect[0], float), cv2.boxPoints(rect).astype(float)
        if cut and .03 < size[0] < .9*size[1]:
            # The picture ends inside the container. It is taken to be as deep as it is wide, continued away from the image centre.
            e = corners[1]-corners[0], corners[2]-corners[1]
            v = min(e, key=np.linalg.norm)
            v = v/np.linalg.norm(v)
            mid = p[ok.shape[0]//2, ok.shape[1]//2, :2] if ok[ok.shape[0]//2, ok.shape[1]//2] else np.zeros(2)
            v = v*(np.sign(v @ (centre-mid)) or 1.)
            far = (corners-centre) @ v > 0
            corners[far] += v*(size[1]-size[0])
            centre = corners.mean(0)
            size = (size[1], size[1])
        row.update(size=size, cut=cut)
        if not (.06 < size[0] and size[1] < .26):
            row["no"] = "size"
            continue
        a = np.arctan2(*(rim[:, :2]-centre).T[::-1])
        row["ring"] = float(np.mean(np.histogram(a, 24, (-np.pi, np.pi))[0] > 0))
        # Look through the opening: the rim outline filled in the image must mostly show something lower than the rim.
        hole = np.zeros(ok.shape, np.uint8)
        cv2.fillConvexPoly(hole, np.rint(c.pixel(obs.camera, np.c_[hull.reshape(-1, 2), np.full(len(hull), top)])).astype(np.int32), 1)
        hole = ok & cv2.erode(hole, np.ones((5, 5), np.uint8)).astype(bool)
        inside = p[hole]
        row["hollow"] = float(np.mean(inside[:, 2] < top-.02)) if len(inside) > 40 else 0.
        if row["ring"] < (.4 if cut else .55) or row["hollow"] < .5:
            row["no"] = "not an open rim"
            continue
        out.append(Bin(centre, top, corners, hull, rim, inside, m, size))
    return out


def receiver(obs, source, others, log):
    """Centre and rim height of where to pour: a container beside the table, else a larger one on it, else just past the table edge."""
    p, ok = c.cloud(obs)
    top_xy = p[ok & (np.abs(p[..., 2]-obs.table_z) < .006), :2]
    x0, x1 = np.quantile(top_xy[:, 0], [.002, .998])
    y0, y1 = np.quantile(top_xy[:, 1], [.002, .998])
    low = ok & (p[..., 2] < obs.table_z-.03) & (p[..., 1] > y0-.05) & (p[..., 1] < y1-.02)      # not the wall behind the table
    for left in (True, False):
        side = low & ((p[..., 0] < x0+.01) if left else (p[..., 0] > x1-.01))
        if side.sum() < 200:
            continue
        ground = float(np.quantile(p[side, 2], .02))
        q = p[side & (p[..., 2] > ground+.10)]
        row = dict(kind="beside", left=left, pixels=len(q), edge=float(x0 if left else x1), ground=ground)
        log.append(row)
        if len(q) < 200:
            continue
        top = float(np.quantile(q[:, 2], .98))
        rim = q[q[:, 2] > top-.03, :2]
        lo, hi = np.quantile(rim, [.02, .98], axis=0)
        row.update(rim=top, lo=lo.tolist(), hi=hi.tolist())
        if hi[1]-lo[1] < .10:
            row["no"] = "narrow"
            continue
        # Always cut off by the image side: taken to be as wide as it is deep, measured from the edge that is seen.
        half = float(np.clip((hi[1]-lo[1])/2, .05, .20))
        mid = np.array([hi[0]-half if left else lo[0]+half, (lo[1]+hi[1])/2])
        row["centre"] = mid.tolist()
        return mid, top, half
    larger = [b for b in others if np.prod(b.size) > 1.5*np.prod(source.size)]
    if larger:
        b = max(larger, key=lambda v: np.prod(v.size))
        log.append(dict(kind="on table", centre=b.xy.tolist()))
        return b.xy, b.top, min(b.size)/2
    for row in log:
        if row["kind"] == "beside":
            x = row["edge"]+(-.13 if row["left"] else .13)
            log.append(dict(kind="past the edge", centre=[x, float((y0+y1)/2)]))
            return np.array(log[-1]["centre"]), obs.table_z, .10
    raise c.PlanningError("no receiver seen")


def grips(b, obs):
    """Places on the rim: outer face, outward normal. Corners and spots with contents next to the wall are left out."""
    out = []
    r = b.rim[:, :2]
    for a in np.linspace(0, 2*np.pi, 16, endpoint=False):
        d = np.array([np.cos(a), np.sin(a)])
        s = (r-b.xy) @ d
        off = np.abs((r-b.xy) @ np.array([-d[1], d[0]]))
        near = r[(off < .018) & (s > 0)]
        if len(near) < 6:
            continue
        # Outer face only: the furthest rim points along this ray.
        far = near[(near-b.xy) @ d > ((near-b.xy) @ d).max()-.012]
        if len(far) < 4:
            continue
        m = far.mean(0)
        v = np.linalg.svd(far-m, full_matrices=False)[2]
        n = v[1]*np.sign(v[1] @ d)
        if np.ptp((far-m) @ v[0]) < .016 or n @ d < .75:
            continue
        depth = (far-m) @ n
        if np.quantile(depth, .95)-np.quantile(depth, .05) > .012:
            continue
        spot = b.xy+d*((m-b.xy) @ n)/(d @ n)        # middle of the seen wall top on this ray
        inside = b.inner[np.linalg.norm(b.inner[:, :2]-(spot-.025*n), axis=1) < .014]
        if len(inside) and inside[:, 2].max() > b.top-DEEP-.016:
            continue
        if not any(np.linalg.norm(spot-q[0]) < .012 for q in out):
            out.append((spot, n))
    return out


def _tree(obs, b):
    p, ok = c.cloud(obs)
    use = ok & (p[..., 2] > obs.table_z+.008) & ~c.own_hands(obs, p)
    q = p[use]
    grown = b.xy+(b.corners-b.xy)*(1+.024/max(b.size[0], .05))
    own = within(grown, q[:, :2]) >= 0 if len(q) else np.zeros(0, bool)
    return (cKDTree(q) if len(q) else None), (cKDTree(q[~own]) if (~own).any() else None)


def _shape(b, table_z, pinch):
    """Corners and wall middles of the container relative to the pinch point, upright."""
    k = np.concatenate([b.corners, (b.corners+np.roll(b.corners, 1, 0))/2])
    return np.concatenate([np.c_[k, np.full(8, z)] for z in (b.top, (b.top+table_z)/2, table_z)])-pinch


def grasp_options(obs, b, hand, start, trees, log):
    whole, rest = trees
    outline = c.body(GAP)
    p0, R0 = start
    out = []
    for spot, n in grips(b, obs):
        P = np.r_[spot, b.top-DEEP]
        t = np.array([-n[1], n[0], 0.])
        for lean in (0., .35, .7, 1.05):
            for sign in ((1., -1.) if lean else (1.,)):
                x = -np.cos(lean)*UP+np.sin(lean)*sign*t
                for half in (1., -1.):
                    R = c.axes(x, half*np.r_[n, 0.])
                    pre = P-.075*x if lean < .6 else P-.05*x+.045*UP
                    X = np.stack([pre, P, P+[0, 0, .10]])
                    Y = np.repeat(R[None], 3, 0)
                    log["tried"] = log.get("tried", 0)+1
                    if (np.einsum("nij,bj->nbi", Y[:2], outline)+X[:2, None])[..., 2].min() < obs.table_z+.005:
                        continue
                    if c.clear(X, Y, outline, rest, .010) < 0:
                        continue
                    out.append(dict(P=P, R=R, pre=pre, n=n, lean=lean, X=X))
    if not out:
        return out
    q, good = c.solve(hand, np.concatenate([o["X"] for o in out]), np.repeat(np.stack([o["R"] for o in out]), 3, 0), obs.table_z)
    keep = []
    for i, o in enumerate(out):
        o["q"], o["good"] = q[3*i:3*i+3], good[3*i:3*i+3]
        if o["good"].any(1).all() and c.path(o["q"], o["good"]) is not None:
            o["cost"] = c.path(o["q"], o["good"])[0]+.3*o["lean"]
            keep.append(o)
    keep.sort(key=lambda o: o["cost"])
    # Alike grips fail alike: the best of every place on the rim first, then the second best of every place, and so on.
    count, order = {}, []
    for i, o in enumerate(keep):
        k = tuple(np.round(o["P"][:2], 3))
        count[k] = count.get(k, 0)+1
        order.append((count[k], i))
    return [keep[i] for _, i in sorted(order)]


def way_in(obs, o, hand, start, whole):
    """Free path from the measured hand pose to the place in front of the rim."""
    outline = c.body(GAP)
    for via in ([], [np.r_[o["pre"][:2], max(o["pre"][2], obs.table_z+.24)]], [np.r_[(o["pre"][:2]+start[0][:2])/2, obs.table_z+.24]]):
        a, Ra, stops = *start, []
        for b in via+[o["pre"]]:
            X, Y = c.line(a, Ra, b, o["R"])
            if not (c.solve(hand, X, Y, obs.table_z)[1].any(1).all() and c.clear(X, Y, outline, whole, .012) > 0):
                break
            stops += list(zip(X, Y))
            a, Ra = b, o["R"]
        else:
            return stops
    return None


def tilt_plan(obs, b, o, hand, goal, brim, rest, deadline):
    """Lift, carry upright, tilt over the receiver. Returns poses or None."""
    rim_z, half = brim
    P, R = o["P"], o["R"]
    S = _shape(b, obs.table_z, P)
    middle = np.r_[b.xy, (b.top+obs.table_z)/2]-P
    mouth = np.r_[b.xy, b.top]-P
    back = b.xy-np.asarray(goal)
    base = np.arctan2(-back[1], -back[0])
    # The middle of the receiver first, then a third of its half width nearer to the table.
    near = back/max(1e-6, np.linalg.norm(back))*half/3
    todo = []
    for shift in (0., 1.):
        for tilt in TILT:
            for az in base+np.deg2rad([0, 45, -45, 90, -90, 135, -135, 180]):
                d = np.array([np.cos(az), np.sin(az), 0.])          # the mouth turns towards d
                axis = np.cross(UP, d)
                K = Rotation.from_rotvec(axis*tilt).as_matrix()
                # Contents leave between the middle of the mouth and its lower lip.
                out = K @ (mouth+d*.2*min(b.size))
                z = max(obs.table_z+CLEAR-(K @ middle)[2], max(obs.table_z, rim_z)+.03-(S @ K.T)[:, 2].min())
                todo += [(tilt, d, axis, K, np.r_[np.asarray(goal)+shift*near-out[:2], z+extra]) for extra in (0., .05)]
    good = c.solve(hand, np.stack([t[4] for t in todo]), np.stack([t[3] @ R for t in todo]), obs.table_z)[1].any(1)
    best, last = None, None
    for (tilt, d, axis, K, final), g in zip(todo, good):
        if perf_counter() > deadline:
            return best
        if best is not None and tilt != last:
            return best
        last = tilt
        if g:
            T = lambda a, axis=axis: Rotation.from_rotvec(axis*a).as_matrix()
            up = P+[0, 0, .10]
            over = np.r_[(final[:2]+up[:2])/2, max(up[2], (up[2]+final[2])/2)]
            legs = [(P, 0.), (up, 0.), (over, 0.), ((over+final)/2, tilt*.25), (final, tilt*.6), (final, tilt)]
            X, A = [P], [0.]
            for (a, s), (e, u) in zip(legs, legs[1:]):
                n = max(1, int(np.ceil(max(np.linalg.norm(e-a)/.08, abs(u-s)/.40))))
                X += [a+(e-a)*i/n for i in range(1, n+1)]
                A += [s+(u-s)*i/n for i in range(1, n+1)]
            X = np.array(X)
            B = np.stack([T(a) for a in A])
            body = np.einsum("nij,bj->nbi", B, S)+X[:, None]
            low = body[1:, :, 2].min()
            if low < obs.table_z+.004 or body[-1, :, 2].min() < rim_z+.02:
                continue
            if rest is not None and rest.query(body[2:].reshape(-1, 3))[0].min() < .012:
                continue
            Y = B @ R
            q, good = c.solve(hand, X, Y, obs.table_z)
            r = c.path(q, good)
            if r is None:
                continue
            value = r[0]+.3*(tilt-TILT[0])
            if best is None or value < best["value"]:
                best = dict(value=value, X=X, Y=Y, A=np.array(A), T=T, tilt=float(tilt), toward=d.tolist(), end=final, body_low=float(low))
    return best


def set_plan(obs, b, o, hand, spot, rest):
    """Lift, carry upright and low, set down on the table at spot."""
    P, R = o["P"], o["R"]
    shift = np.r_[np.asarray(spot)-b.xy, 0.]
    for up in (.10, .07, .13):
        legs = [P, P+up*UP, P+up*UP+shift, P+shift+.004*UP]
        X = [P]
        for a, e in zip(legs, legs[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(e-a)/.08)))
            X += [a+(e-a)*i/n for i in range(1, n+1)]
        X = np.array(X)
        S = _shape(b, obs.table_z, P)
        if rest is not None and rest.query((S+X[1:, None]).reshape(-1, 3))[0].min() < .012:
            continue
        back = X[-1]-.09*R[:, 0]
        q, good = c.solve(hand, np.r_[X, back[None]], np.repeat(R[None], len(X)+1, 0), obs.table_z)
        r = c.path(q, good)
        if r is not None:
            return dict(value=r[0], X=X, back=back)
    return None


def spots(obs, b, rest, toward):
    """Bare table near the middle, where both hands reach, nearest to the receiver's side first."""
    p, ok = c.cloud(obs)
    flat = p[ok & (np.abs(p[..., 2]-obs.table_z) < .006), :2]
    tree, r = cKDTree(flat), .5*np.hypot(*b.size)+.02
    out = []
    for x in np.sign(toward or -1.)*np.array([.05, .10, 0., .15]):
        for y in (-.12, -.06, -.18, 0.):
            s = np.array([x, y])
            if np.linalg.norm(s-b.xy) < .07:
                continue
            ring = s+r*np.stack([np.cos(np.arange(12)*np.pi/6), np.sin(np.arange(12)*np.pi/6)], 1)
            own = np.linalg.norm(ring-b.xy, axis=1) < r+.04
            if (tree.query(ring)[0] > .02)[~own].any():
                continue
            if rest is not None and np.min(np.linalg.norm(rest.data[:, :2]-s, axis=1)) < r:
                continue
            out.append(s)
    return out


def choose(obs, move, b, goal, brim, hands, d, budget, final):
    trees = _tree(obs, b)
    state = {h: move.state(h)[:2] for h in c.HANDS}
    d["hands"] = {}
    ready = {}
    for h in hands:
        log = d["hands"].setdefault(h, {})
        ready[h] = grasp_options(obs, b, h, state[h], trees, log)
        log["graspable"] = len(ready[h])
    # One hand for everything is better than a hand change. Nearer hand first.
    order = sorted(hands, key=lambda h: np.linalg.norm(state[h][0][:2]-b.xy))
    fails = d["fails"] = {}

    def no(why):
        fails[why] = fails.get(why, 0)+1

    def direct(count, until):
        for h in order:
            for o in ready[h][:count]:
                if perf_counter() > until:
                    return None
                t = tilt_plan(obs, b, o, h, goal, brim, trees[1], until)
                if t is None:
                    no(h+": pouring pose")
                    continue
                stops = way_in(obs, o, h, state[h], trees[0])
                if stops is None:
                    no(h+": way to the rim")
                    continue
                return dict(kind="pour", hand=h, grip=o, stops=stops, **t)

    def change(until):
        for h in order:
            other = c.HANDS[1-c.HANDS.index(h)]
            for s in spots(obs, b, trees[1], goal[0]):
                if perf_counter() > until:
                    return None
                # Could the other hand finish from there?
                e = b.moved(s)
                later = grasp_options(obs, e, other, move.state(other)[:2], (None, None), {})
                if not any(tilt_plan(obs, e, o, other, goal, brim, None, until) for o in later[:3]):
                    no(h+": spot of no use to the other hand")
                    continue
                for o in ready[h][:8]:
                    t = set_plan(obs, b, o, h, s, trees[1])
                    stops = way_in(obs, o, h, state[h], trees[0]) if t else None
                    if stops is not None:
                        return dict(kind="hand over", hand=h, grip=o, stops=stops, spot=s, **t)
                    no(h+": carrying to the spot")
    t = perf_counter()
    # Short search first so that the first motion stays early; the long one only when nothing was found.
    best = direct(16, t+budget)
    if best is None and not final:
        best = change(t+2*budget)
    best = best or direct(60, t+4*budget)
    need(best is not None, "no hand can carry the container to the receiver")
    return best


class Missed(c.PlanningError):
    pass


def stayed(obs, new, b):
    """Share of the container's pixels whose depth is what it was before the lift."""
    a, z = obs.camera.depth[b.mask], new.camera.depth[b.mask]
    return float(np.mean(np.abs(a-z) < .004))


def attempt(env, obs, move, d, plans, planner, look, memory):
    d["seen"] = []
    found = bins(obs, d["seen"])
    if memory.get("spot") is not None:
        found = [b for b in found if np.linalg.norm(b.xy-memory["spot"]) < .10]
        need(found, "container not seen where it was set down")
    need(found, "no open container on the table")
    # A receiver standing on the table is the larger one, so the source is never the largest of two unlike ones.
    if len(found) > 1:
        box = c.ask(planner, obs, obs.instruction, plans, move.tracked, env) if look == 0 else None
        if box is not None:
            from lid import _overlap
            found.sort(key=lambda b: -_overlap(b.mask, box))
            need(_overlap(found[0].mask, box) > .5, "the model box holds none of the containers")
        else:
            need(memory.get("size") is not None, "two containers")
            found.sort(key=lambda b: abs(np.prod(b.size)-memory["size"]))
    b = found[0]
    memory["size"] = float(np.prod(b.size))
    d["bin"] = dict(xy=b.xy.tolist(), size=b.size, height=b.top-obs.table_z)
    if memory.get("goal") is None:
        rows = d["receiver"] = []
        memory["goal"] = receiver(obs, b, found[1:], rows)
    goal, rim_z, half = memory["goal"]
    arm = c.named_arm(obs.instruction)
    best = choose(obs, move, b, goal, (rim_z, half), [arm] if arm and memory.get("spot") is None else list(c.HANDS), d, 1.5 if not env.steps else 6., memory.get("spot") is not None)
    hand, o = best["hand"], best["grip"]
    d["choice"] = dict(kind=best["kind"], hand=hand, lean_deg=float(np.rad2deg(o["lean"])), pinch=o["P"].tolist(), cost=float(best["value"]),
                       tilt_deg=float(np.rad2deg(best["tilt"])) if "tilt" in best else None, spot=best["spot"].tolist() if "spot" in best else None)
    P, R, wide = o["P"], o["R"], c.command(GAP)
    for i, (x, r) in enumerate(best["stops"]):
        last = i+1 == len(best["stops"])
        move.go(hand, x, r, wide, "approach", tolerance=.006 if last else .02, allow=.03)
    move.go(hand, P, R, wide, "lower", tolerance=.004, allow=.012)
    width = move.go(hand, P, R, 0., "grasp", dwell=3)
    if move.done:
        return True

    def give_up(x, r, why):
        move.go(hand, x, r, 1., "release", dwell=2, allow=.05)
        move.go(hand, x-.08*r[:, 0], r, 1., "retract", allow=.06)
        raise Missed(why)
    if not .02 < width < .85*GAP/(2*c.OPEN):
        give_up(P, R, "no wall between the pads")
    X = best["X"]
    k = next((i for i, x in enumerate(X) if x[2] >= P[2]+.06), len(X)-1)
    for x in X[1:k+1]:
        now = move.go(hand, x, R, 0., "lift", tolerance=.010, allow=.03)
        if move.done:
            return True
    same = stayed(obs, env.observe(), b)
    d["after_lift"] = dict(unchanged=same, grip_mm=90*now)
    if now < .02 or same > .4:      # a lifted one is at least 6 cm nearer to the camera everywhere
        # Do not open high up: the container may hang half held. Go back down first.
        move.go(hand, P+.004*UP, R, 0., "lower", allow=.05)
        give_up(P+.004*UP, R, "container did not come up")
    if best["kind"] == "hand over":
        for x in X[k+1:]:
            now = move.go(hand, x, R, 0., "transport", tolerance=.010, allow=.03)
            if move.done:
                return True
        move.go(hand, X[-1], R, 1., "release", dwell=2)
        move.go(hand, best["back"], R, 1., "retract", allow=.04)
        # Leave the picture and the other hand's way.
        home = obs.arms[hand].xyz
        move.go(hand, np.r_[home[:2], max(home[2], best["back"][2])], c.axes(-UP, [0., 1., 0.]), 1., "clear", tolerance=.02, allow=.25)
        memory["spot"] = best["spot"]
        return False
    for x, r, a in list(zip(X, best["Y"], best["A"]))[k+1:]:
        now = move.go(hand, x, r, 0., "pour" if a else "transport", tolerance=.010, allow=.03)
        if move.done:
            return True
        need(now > .02, "container lost on the way")
    end, turn = best["end"], best["T"]
    for i in range(3):
        for a, z in ((-.30, .02), (.0, -.01)):
            x, r = end+z*UP, turn(best["tilt"]+a) @ R
            if c.solve(hand, x[None], r[None], obs.table_z)[1].any():
                move.go(hand, x, r, 0., "shake", tolerance=.012, allow=.05)
            if move.done:
                return True
    d["held"] = True                # keep holding above the receiver
    return True


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"], memory, frame = [], {}, obs
        for look in range(4):       # one hand change costs one look; at most two missed grips
            if look:
                frame = env.observe()
            if save_frame:
                save_frame(look, frame)
            d = {}
            detail["looks"].append(d)
            try:
                if attempt(env, frame, move, d, plans, planner, look, memory):
                    return
            except Missed as e:
                d["missed"] = str(e)
                if sum("missed" in v for v in detail["looks"]) >= 2:
                    break
        raise c.PlanningError(detail["looks"][-1].get("missed", "not poured"))
    return c.session(env, obs, obs.instruction, "pour", run)
