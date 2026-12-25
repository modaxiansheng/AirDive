"""Scan a box: one hand holds the box up, the other holds the scanner and points its window at the box from close by.

Shape finds both. A lying hand scanner is long, with a thin handle that is off the table and a wide head at one end; the head rests
on its window. So the window is the underside of the head. Hand scanners look a little forward of that underside; how much differs
between models, so the wrist sweeps through 25, 12 and 38 degrees, at three heights of the box side: what part of the box carries the code
is not known. The box is a block with a level top. The model is asked only when two regions fit a role.

Every pose of both hands, and the free space between the two arms, is checked in the arm model before the first command.
Never run in a simulator.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import contact5 as c
from contact5 import need, UP

LOOKS = np.deg2rad([25., 12., 38.])     # beam forward of the normal of the underside
BEHIND = .070                           # grip on the handle, behind the window
FREE = .014                             # air between window and box
FAR = .064                              # a code is read from close by: farthest distance from the window to the axis of the box
WIDE = .050
ROWS = (.5, .28, .06)                  # heights of the sweep, as part of the box height


def select(text):
    s = c.words(text)
    both = re.search(r"\b(?:near|to|with|opposite|align)\b", s) and re.search(r"\b(?:both|simultaneously|together|parallel|at the same time|at once|one arm)\b", s)
    if not (re.search(r"\bscan(?:s|ning|ned)?\b", s) or both) or not re.search(r"\bscanner\b", s) or re.search(r"\b(?:not|never|without|sign|qr)\b", s):
        return False
    return bool(re.search(r"\b(?:tea ?box|box|tea (?:container|storage|pack|tin)|container|case|pack|package|carton|cube)\b", s))


@dataclass(eq=False)
class Scanner:
    mask: np.ndarray
    pts: np.ndarray
    axis: np.ndarray        # horizontal, from the handle to the head
    window: np.ndarray      # middle of the underside of the head
    grip: np.ndarray


@dataclass(eq=False)
class Box:
    mask: np.ndarray
    pts: np.ndarray
    foot: np.ndarray        # middle of the underside
    yaw: float              # direction of the long side
    size: np.ndarray        # short, long
    height: float


def regions(obs):
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    use = ok & (z > .005) & (z < .26) & ~c.own_hands(obs, p)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(use.astype("uint8"))
    for k in range(1, n):
        if stat[k][4] >= 250:
            m = lab == k
            yield [int(v) for v in stat[k][:4]], m, p[m], z[m]


def as_scanner(obs, m, q, zq):
    xy = q[:, :2]
    _, size, _ = cv2.minAreaRect(np.ascontiguousarray(xy, dtype="float32"))
    short, long = sorted(size)
    if not (.030 < short < .075 and .115 < long < .20 and .045 < zq.max() < .11):
        return None
    mid = xy.mean(0)
    a = np.linalg.eigh(np.cov((xy-mid).T))[1][:, 1]
    for turn in range(3):               # the axis of the handle, not of the whole outline
        n = np.array([-a[1], a[0]])
        t, y = (xy-mid) @ a, (xy-mid) @ n
        edges = np.arange(t.min(), t.max(), .0125)
        rows = []
        for lo in edges:
            u = (t >= lo) & (t < lo+.0125)
            if u.sum() >= 12:
                rows.append((lo+.00625, np.ptp(y[u]), (y[u].max()+y[u].min())/2, np.quantile(zq[u], .05), np.quantile(zq[u], .97)))
        r = np.array(rows)
        if len(r) < 7:
            return None
        k = len(r)//2
        if r[:k, 1].max() > r[-k:, 1].max():        # the head is the wide end
            a = -a
            continue
        thin = np.median(r[1:k+1, 1])
        head = r[:, 1] > 1.35*thin
        handle = ~head & (r[:, 0] < r[head, 0].min() if head.any() else True)
        if not head.any() or handle.sum() < 4 or turn == 2:
            break
        slope = np.polyfit(r[handle, 0], r[handle, 2], 1)[0]
        if abs(slope) < .01:
            break
        a = a+slope*n
        a = a/np.linalg.norm(a)
    if not head.any() or handle.sum() < 4 or thin > .042 or r[-1, 0] <= r[handle, 0].max():
        return None
    front = t.max()
    start = max(r[head, 0].min(), front-.05)
    w = (start+front)/2                                  # middle of the head along the axis
    yw = float(np.interp(w, r[:, 0], r[:, 2]))
    g = w-BEHIND
    j = np.argmin(np.abs(r[:, 0]-g))
    if not t.min()+.01 < g or not handle[j]:
        j = int(np.flatnonzero(handle)[np.argmin(np.abs(r[handle, 0]-g))])
        g = r[j, 0]
    if g < t.min()+.012:
        return None
    low = max(r[j, 3], r[j, 4]-.026)
    height = max(.016, (low+r[j, 4])/2-.002)
    at = lambda s, off, h: np.r_[mid+s*a+off*n, obs.table_z+h]
    return Scanner(m, q, np.r_[a, 0.], at(w, yw, .004), at(g, r[j, 2], height))


def as_box(obs, m, q, zq):
    top = float(np.quantile(zq, .99))
    if not .05 < top < .12:
        return None
    deck = q[zq > top-.014, :2]
    mid, size, ang = cv2.minAreaRect(np.ascontiguousarray(deck, dtype="float32"))
    short, long = sorted(size)
    if not (.032 < short < .085 and long < .115 and len(deck) > .35*len(q) and len(deck) > 120):
        return None
    _, all_, _ = cv2.minAreaRect(np.ascontiguousarray(q[:, :2], dtype="float32"))
    if max(all_) > long+.03:
        return None
    yaw = np.deg2rad(ang)+(np.pi/2 if size[0] < size[1] else 0.)
    return Box(m, q, np.r_[np.array(mid), obs.table_z], float(yaw), np.array([short, long]), top)


def find(obs, log):
    scanners, boxes = [], []
    for box, m, q, zq in regions(obs):
        s, b = as_scanner(obs, m, q, zq), as_box(obs, m, q, zq)
        log.append(dict(box=box, scanner=s is not None, block=b is not None))
        if s is not None:
            scanners.append(s)
        elif b is not None:
            boxes.append(b)
    return scanners, boxes


def ranked(found, box):
    """Several shapes in the order in which the model box holds them."""
    if len(found) < 2 or box is None:
        return found
    h, w = found[0].mask.shape
    x0, y0, x1, y1 = np.asarray(box)*[w, h, w, h]/1000

    def value(g):
        y, x = np.nonzero(g.mask)
        inside = ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)).mean()
        return inside*min(1., np.ptp(x)*np.ptp(y)/max(1., (x1-x0)*(y1-y0)))
    return sorted(found, key=value, reverse=True)


def frame(first, second):
    x = first/np.linalg.norm(first)
    y = second-(second @ x)*x
    y = y/np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def beam(s, look):
    """Direction the window looks to while the scanner lies on the table."""
    return -np.cos(look)*UP+np.sin(look)*s.axis


def aim(s, R0, b, roll, look, target, dis):
    """Pinch point and wrist that bring the window to `dis` before the target, looking along b. roll turns the scanner about b."""
    side = np.cross(b, UP)
    head = np.cos(roll)*UP+np.sin(roll)*side
    Q = frame(b, head) @ frame(beam(s, look), s.axis).T
    return target-dis*b-Q @ (s.window-s.grip), Q @ R0, Q


class Arms:
    """Free space between two arms with what they carry."""
    def __init__(self, table_z):
        self.table = table_z

    def balls(self, hand, q):
        h = c.robot().hands[hand]
        use = h.ball_i >= 2
        return h.balls(*h.frames(np.atleast_2d(q)))[:, use], h.ball_r[use]


def block(b):
    """Points on the surface of the box about the middle of its foot, long side along x."""
    k = np.linspace(-.5, .5, 5)
    g = np.array([(x, y, z) for x in k for y in k for z in k+.5 if max(abs(x), abs(y), abs(z-.5)) > .49])
    return g*[b.size[1], b.size[0], b.height]


def outline(s):
    """Visible points of the scanner."""
    return s.pts[np.linspace(0, len(s.pts)-1, min(220, len(s.pts))).astype(int)]


def grasps(s, b, hands, table_z):
    """Upright grasps: across the handle, across the short side of the box."""
    a, d = hands
    across = np.cross(UP, s.axis)
    Rs = [c.axes(-UP, h*across) for h in (1., -1.)]
    short = np.array([-np.sin(b.yaw), np.cos(b.yaw), 0.])
    Rb = [c.axes(-UP, h*short) for h in (1., -1.)]
    pinch = b.foot+max(.03, b.height-.020)*UP
    return a, Rs, d, Rb, pinch


def plan(obs, s, b, state, log):
    t0, tz = perf_counter(), obs.table_z
    home = {k: c.robot().hands[k].home for k in c.HANDS}
    order = min((("left", "right"), ("right", "left")), key=lambda o: np.linalg.norm(s.grip[:2]-home[o[0]][:2])+np.linalg.norm(b.foot[:2]-home[o[1]][:2]))
    a, Rs, d, Rb, pinch = grasps(s, b, order, tz)
    p, ok = c.cloud(obs)
    solid = ok & (p[..., 2] > tz+.006) & ~c.own_hands(obs, p)
    grow = lambda m: cv2.dilate(m.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    trees = {}
    for key, own in (("s", s.mask), ("b", b.mask)):
        rest = p[solid & ~grow(own)]
        trees[key] = cKDTree(rest) if len(rest) else None
    whole = cKDTree(p[solid])
    body = c.body(WIDE)
    why = {}

    def no(reason):
        why[reason] = why.get(reason, 0)+1

    def reach(hand, point, options, tree, wide, up):
        """Upright grasps that can be reached, entered and lifted."""
        out = []
        for R in options:
            pre = point+.075*UP
            q, good = c.solve(hand, np.stack([pre, point, point+up*UP]), np.repeat(R[None], 3, 0), tz)
            if not good.any(1).all() or c.path(q, good) is None:
                no("grasp out of reach")
                continue
            if c.clear(np.stack([pre, point]), np.repeat(R[None], 2, 0), c.body(wide), tree, .005) < 0:
                no("something beside the object")
                continue
            p0, R0 = state[hand]
            top = max(p0[2], pre[2])+.02
            for via in ([], [np.r_[pre[:2], top]]):
                stops, x, Rx = [], p0, R0
                for y in [*via, pre]:
                    X, Y = c.line(x, Rx, y, R)
                    if not c.solve(hand, X, Y, tz)[1].any(1).all() or c.clear(X, Y, c.body(wide), whole, .004) < 0:
                        break
                    stops += list(zip(X, Y))
                    x, Rx = y, R
                else:
                    out.append((R, stops))
                    break
            else:
                no("no free way to the object")
        return out
    up = .11
    gs, gb = reach(a, s.grip, Rs, trees["s"], WIDE, up), reach(d, pinch, Rb, trees["b"], min(.088, b.size[0]+.018), up)
    need(gs, "scanner: "+max(why, key=why.get, default="no grasp"))
    need(gb, "box: "+max(why, key=why.get, default="no grasp"))
    sign = 1. if a == "left" else -1.                   # from the scanner hand towards the box hand
    half = b.size[1]/2                                  # the fingers hold the two long faces, the beam meets a short one
    dis = min(FAR, half+FREE)
    cube, cloud_ = block(b), outline(s)
    arms = Arms(tz)
    places = [np.array([sign*x, y, tz+z]) for z in (.13, .18, .23) for y in (-.10, -.04, -.16, .02) for x in (.04, 0., .08, -.04)]
    best, checked = None, 0
    for Rg, sstops in gs:
        for foot in places:
            if best is not None or perf_counter()-t0 > 3.2:
                break
            for phi in np.deg2rad([0., 25., -25., 50., -50.]):
                f = np.array([sign*np.cos(phi), np.sin(phi), 0.])
                # Box: long side along the beam.
                hold = []
                for R, bstops in gb:
                    long0 = np.array([np.cos(b.yaw), np.sin(b.yaw), 0.])
                    for flip in (1., -1.):
                        turn = np.arctan2(*(np.cross(long0, flip*f)[2], long0 @ (flip*f)))
                        Q = Rotation.from_rotvec(turn*UP).as_matrix()
                        hold.append((foot+pinch-b.foot, Q @ R, Q, bstops, R))
                P = np.stack([h[0] for h in hold])
                q, good = c.solve(d, P, np.stack([h[1] for h in hold]), tz)
                if not good.any():
                    no("holding place out of reach for the box")
                    continue
                rolls = np.deg2rad([0., 45., -45., 90., -90., 135., -135., 180.])
                target = foot+ROWS[0]*b.height*UP
                A = [aim(s, Rg, f, r, LOOKS[0], target, dis) for r in rolls]
                qa, ga = c.solve(a, np.stack([x[0] for x in A]), np.stack([x[1] for x in A]), tz)
                for i in np.flatnonzero(ga.any(1)):
                    X, Rx, Qx = A[i]
                    tool = (cloud_-s.grip) @ Qx.T+X
                    if tool[:, 2].min() < tz+.025:
                        no("scanner touches the table")
                        continue
                    back = aim(s, Rg, f, rolls[i], LOOKS[0], target, dis+.09)[:2]
                    for h, (Bp, Br, Bq, bstops, R0b) in enumerate(hold):
                        if not good[h].any() or perf_counter()-t0 > 3.2:
                            continue
                        checked += 1
                        held = cube @ np.array([[np.cos(b.yaw), np.sin(b.yaw), 0], [-np.sin(b.yaw), np.cos(b.yaw), 0], [0, 0, 1.]]) @ Bq.T+foot
                        if cKDTree(held).query(tool)[0].min() < .006:
                            no("scanner touches the box")
                            continue
                        lineA = c.line(s.grip+up*UP, Rg, *back)
                        lineA2 = c.line(*back, X, Rx)
                        PA, RA = np.r_[(s.grip+up*UP)[None], lineA[0], lineA2[0]], np.r_[Rg[None], lineA[1], lineA2[1]]
                        q1, g1 = c.solve(a, PA, RA, tz)
                        r1 = c.path(q1, g1)
                        if r1 is None:
                            no("scanner turn out of reach")
                            continue
                        lineB = c.line(pinch+up*UP, R0b, Bp, Br)
                        PB, RB = np.r_[(pinch+up*UP)[None], lineB[0]], np.r_[R0b[None], lineB[1]]
                        q2, g2 = c.solve(d, PB, RB, tz)
                        r2 = c.path(q2, g2)
                        if r2 is None:
                            no("box way out of reach")
                            continue
                        qA, qB = q1[np.arange(len(q1)), r1[1]], q2[np.arange(len(q2)), r2[1]]
                        gap = apart(arms, a, qA, PA, RA, Rg, cloud_-s.grip, d, qB[-1:], held)
                        if gap < .008:
                            no("the arms meet at the box")
                            continue
                        # While the box is on its way the scanner waits where it was lifted.
                        carried = [(cube @ np.array([[np.cos(b.yaw), np.sin(b.yaw), 0], [-np.sin(b.yaw), np.cos(b.yaw), 0], [0, 0, 1.]])+b.foot-pinch) @ (M @ R0b.T).T+P_ for P_, M in zip(PB, RB)]
                        if min(apart(arms, a, qA[:1], PA[:1], RA[:1], Rg, cloud_-s.grip, d, qB[j:j+1], carried[j]) for j in range(len(PB))) < .008:
                            no("the box passes the scanner hand")
                            continue
                        passes = []
                        for row in ROWS:
                            for look in (LOOKS if row != ROWS[1] else LOOKS[::-1]):
                                xs, rs, qs = aim(s, Rg, f, rolls[i], look, foot+row*b.height*UP, dis)
                                qw, gw = c.solve(a, xs, rs, tz)
                                if not gw.any():
                                    continue
                                near = np.where(gw[0], np.linalg.norm(qw[0]-qA[-1], axis=1), np.inf).argmin()
                                T = (cloud_-s.grip) @ qs.T+xs
                                if T[:, 2].min() > tz+.02 and cKDTree(held).query(T)[0].min() > .005 and apart(arms, a, qw[:, near], xs[None], rs[None], Rg, cloud_-s.grip, d, qB[-1:], held) > .006:
                                    passes.append((row, float(look), xs, rs))
                        if len({v[0] for v in passes}) < len(ROWS):
                            no("the sweep does not reach the whole side")
                            continue
                        v = r1[0]+r2[0]+.3*abs(phi)-4*min(gap, .04)
                        best = dict(value=float(v), a=a, d=d, Rg=Rg, sstops=sstops, bstops=bstops, R0b=R0b, pinch=pinch, up=up, A=(PA, RA), nback=len(lineA[0]), B=(PB, RB),
                                    f=f, roll=float(rolls[i]), target=target, passes=passes, dis=float(dis), gap=float(gap))
                        break
                    if best:
                        break
                if best:
                    break
    log.update(refused=why, checked=checked, ms=round(1e3*(perf_counter()-t0)))
    need(best is not None, "no common place: "+max(why, key=why.get, default="none"))
    log["choice"] = dict(scanner=a, box=d, target=best["target"].tolist(), sweep=[[v[0], round(float(np.degrees(v[1])))] for v in best["passes"]], beam=best["f"].tolist(), roll_deg=float(np.degrees(best["roll"])), dis=best["dis"], gap=best["gap"])
    return best


def apart(arms, a, qA, PA, RA, R0, tool, d, qB, box):
    """Least free space between the scanner arm with the scanner and the box arm with the box."""
    xa, ra = arms.balls(a, qA)
    xb, rb = arms.balls(d, qB)
    out = np.inf
    for k in range(len(xa)):
        T = tool @ (RA[k] @ R0.T).T+PA[k]
        out = min(out, float((np.linalg.norm(xa[k][:, None]-xb[0][None], axis=2)-ra[:, None]-rb[None]).min()),
                  float((np.linalg.norm(xa[k][:, None]-box[None], axis=2)-ra[:, None]).min()),
                  float((np.linalg.norm(xb[0][:, None]-T[None], axis=2)-rb[:, None]).min()))
    return out


def attempt(env, obs, move, detail, plans, planner):
    seen = []
    detail["regions"] = seen
    scanners, boxes = find(obs, seen)
    need(scanners, "no lying scanner")
    need(boxes, "no block with a level top")
    scanners = ranked(scanners, c.ask(planner, obs, "grab the scanner", plans, move.tracked, env) if len(scanners) > 1 else None)
    noun = "tea box" if re.search(r"\btea\b", c.words(obs.instruction)) else "box"
    boxes = ranked(boxes, c.ask(planner, obs, "grab the "+noun, plans, move.tracked, env) if len(boxes) > 1 else None)
    state = {k: move.state(k)[:2] for k in c.HANDS}
    k, detail["tried"] = None, []
    for s, b in sorted(((s, b) for s in scanners[:2] for b in boxes[:2]), key=lambda v: scanners.index(v[0])+boxes.index(v[1])):
        note = dict(scanner=dict(axis_deg=float(np.degrees(np.arctan2(s.axis[1], s.axis[0]))), window=s.window.tolist(), grip=s.grip.tolist()),
                    box=dict(foot=b.foot.tolist(), size=b.size.tolist(), height=b.height, yaw_deg=float(np.degrees(b.yaw))))
        detail["tried"].append(note)
        try:
            k = plan(obs, s, b, state, note)
            break
        except c.PlanningError as e:        # nothing has moved: the next pair may have a motion
            note["no"] = str(e)
    need(k is not None, detail["tried"][0].get("no", "no motion"))
    a, d = k["a"], k["d"]
    for hand, stops, R, point, gap in ((a, k["sstops"], k["Rg"], s.grip, WIDE), (d, k["bstops"], k["R0b"], k["pinch"], min(.088, b.size[0]+.018))):
        wide = c.command(gap)
        for i, (x, r) in enumerate(stops):
            move.go(hand, x, r, wide, "approach", tolerance=.02 if i+1 < len(stops) else .006, allow=.03)
        move.go(hand, point, R, wide, "lower", tolerance=.004, allow=.012)
        width = move.go(hand, point, R, 0., "grasp", dwell=3, allow=.012)
        if move.done:
            return
        if width < .02:
            move.go(hand, point, R, wide, "release", dwell=2)
            move.go(hand, point+.09*UP, R, 1., "retract", allow=.05)
            raise Missed(("scanner" if hand == a else "box")+" not held")
        width = move.go(hand, point+k["up"]*UP, R, 0., "lift", tolerance=.010, allow=.03)
        if move.done:
            return
        need(width >= .02, ("scanner" if hand == a else "box")+" lost")
    for x, r in zip(*[v[1:] for v in k["B"]]):
        move.go(d, x, r, 0., "hold", tolerance=.010, allow=.03)
        if move.done:
            return
    PA, RA = (v[1:] for v in k["A"])
    for i, (x, r) in enumerate(zip(PA, RA)):
        move.go(a, x, r, 0., "point", tolerance=.010 if i < k["nback"] else .005, allow=.03)
        if move.done:
            return
    for row, look, x, r in k["passes"]:
        try:
            move.go(a, x, r, 0., "sweep", tolerance=.005, allow=.05)
        except c.PlanningError:
            continue
        if move.done:
            return
    detail["swept"] = True


class Missed(c.PlanningError):
    pass


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"], frame_ = [], obs
        for look in range(2):
            if look:
                frame_ = env.observe()
            if save_frame:
                save_frame(look, frame_)
            e = {}
            detail["looks"].append(e)
            try:
                return attempt(env, frame_, move, e, plans, planner)
            except Missed as x:
                e["missed"] = str(x)
                if look or any(m["phase"] == "lift" for m in move.log):      # something is in a hand: a new plan would not know
                    raise
    return c.session(env, obs, obs.instruction, "scan6", run)
