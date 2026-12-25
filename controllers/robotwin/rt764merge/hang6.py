"""Hang a mug by its handle on the slanted rod of a stand.

Measured: the rod (tip, root, direction) and the pole it grows from; the mug as an upright cylinder with rim circle, and the
handle as everything outside that circle. The hand pinches the wall of the rim from above. The mug is turned until the hole
of the handle looks along the rod, threaded over the tip, moved toward the pole and let go. All of it, both ends and the way,
is searched in the arm model with the observed stand as an obstacle before the first command.
"""
from __future__ import annotations
from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import contact5 as c
from contact5 import PlanningError, UP, need

DEEP = .020                     # how far the pads reach below the rim
MIDDLE = True                   # set the mug down in the middle first when the sentence asks for it; False hangs it directly


class Missed(PlanningError):
    pass


def select(text):
    s = c.words(text)
    if re.search(r"\b(not|never|without|except|instead|or|take off|remove|unhang|off)\b", re.sub(r"\boff white\b", "white", s)):
        return False
    if not re.search(r"\b(?:mug|cup)\b", s) or not re.search(r"\b(?:rack|hook|stand|peg|holder)\b", s):
        return False
    return bool(re.search(r"\b(?:hang|hangs|hook|attach|secure)\b.*\b(?:on|onto|to)\b.*\b(?:rack|hook|stand|peg|holder)\b", s) or
                re.search(r"\b(?:move|transfer|place|put)\b.*\b(?:on|onto|to) (?:the |a )?(?:\w+ ){0,3}rack\b", s))


@dataclass
class Rod:
    tip: np.ndarray
    root: np.ndarray
    way: np.ndarray             # unit vector from the tip to the root
    thick: float
    pole: np.ndarray            # xy of the pole's axis
    pole_r: float


@dataclass
class Mug:
    centre: np.ndarray          # xy of the axis
    radius: float               # outer
    height: float
    angle: float                # direction of the handle
    reach: float                # farthest handle point from the axis
    hole: float                 # distance of the middle of the hole from the axis
    level: float                # its height above the table
    mask: np.ndarray


def rods(obs, p, live, log):
    """Upright poles with one thin straight branch."""
    tz = obs.table_z
    z = p[..., 2]-tz
    use = live & (z > .07) & (z < .30)
    q = p[use]
    if len(q) < 80:
        return []
    cell = np.floor((q[:, :2]-q[:, :2].min(0))/.004).astype(int)
    grid = np.zeros(cell.max(0)+3, np.uint8)
    grid[cell[:, 0]+1, cell[:, 1]+1] = 1
    n, lab = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), np.uint8)))
    which = lab[cell[:, 0]+1, cell[:, 1]+1]
    out = []
    for i in range(1, n):
        s = q[which == i]
        if len(s) < 100 or max(np.ptp(s[:, :2], axis=0)) > .20:
            continue
        h = s[:, 2]-tz
        row = dict(points=len(s), xy=s[:, :2].mean(0).round(3).tolist(), top=float(h.max()))
        log.append(row)
        # The pole: the place that is filled at every level. Only its near side is seen.
        bins = np.arange(.07, min(h.max(), .20)-.005, .015)
        if len(bins) < 6:
            row["no"] = "low"
            continue
        near = np.array([[np.quantile(s[(h >= b) & (h < b+.015)][:, k], v) if ((h >= b) & (h < b+.015)).sum() > 3 else np.nan
                          for k, v in ((0, .02), (0, .98), (1, .02), (1, .98))] for b in bins])
        if np.isnan(near).any():
            row["no"] = "gaps"
            continue
        low = near[:2].mean(0)                       # below the branch there is only the pole
        wide = low[1]-low[0]
        if not .008 < wide < .06:
            row["no"] = "foot of the pole"
            continue
        r = wide/2
        face = low[2]                                # nearest side to the camera
        axis = np.array([(low[0]+low[1])/2, face+r])
        d = np.linalg.norm(s[:, :2]-axis, axis=1)
        b = s[d > r+.004]
        if len(b) < 40:
            row["no"] = "no branch"
            continue
        m = b.mean(0)
        u = np.linalg.svd(b-m, full_matrices=False)[2][0]
        u = u if u[2] < 0 else -u                    # downward, to the root
        t = (b-m) @ u
        off = np.linalg.norm(b-m-t[:, None]*u, axis=1)
        thick = float(2*np.quantile(off, .9))
        length = float(np.ptp(np.quantile(t, [.01, .99])))
        slope = float(np.rad2deg(np.arcsin(-u[2])))
        row.update(length=length, thick=thick, slope=slope)
        if not (length > .035 and thick < .024 and 12 < slope < 80 and np.linalg.norm((m+u*np.quantile(t, .99))[:2]-axis) < r+.03):
            row["no"] = "not a rod"
            continue
        # Seen from above and in front, the surface points lie on the near side: the middle is one radius further back.
        ray = m-obs.camera.T[:3, 3]
        ray = ray-(ray @ u)*u
        core = m+ray/np.linalg.norm(ray)*.35*thick
        tip, root = core+u*np.quantile(t, .005), core+u*np.quantile(t, .995)
        k = (axis-tip[:2]) @ u[:2]/max(1e-9, u[:2] @ u[:2])-r/max(.2, np.linalg.norm(u[:2]))
        root = tip+u*max(length, float(min(k, length+.02)))
        out.append(Rod(tip, root, u, thick, axis, float(r)))
        row.update(tip=tip.round(4).tolist(), root=root.round(4).tolist(), pole=axis.round(4).tolist(), pole_r=float(r))
    return out


def _circle(xy):
    A = np.c_[2*xy, np.ones(len(xy))]
    x = np.linalg.lstsq(A, (xy**2).sum(1), rcond=None)[0]
    return x[:2], float(np.sqrt(max(0., x[2]+x[:2] @ x[:2])))


def mugs(obs, p, live, log):
    tz = obs.table_z
    z = p[..., 2]-tz
    n, lab, st, _ = cv2.connectedComponentsWithStats((live & (z > .006) & (z < .20)).astype(np.uint8), connectivity=4)
    h, w = z.shape
    out = []
    for i in range(1, n):
        x, y, a, b, k = st[i]
        if k < 500 or min(x, y, w-x-a, h-y-b) < 1:
            continue
        mask = lab == i
        q = p[mask]
        H = float(np.quantile(q[:, 2]-tz, .99))
        row = dict(pixels=int(k), height=H, xy=q[:, :2].mean(0).round(3).tolist())
        log.append(row)
        if not .05 < H < .16:
            row["no"] = "height"
            continue
        # The rim is the round edge at the top. A handle that reaches up to it falls out as an outlier.
        rim = q[q[:, 2]-tz > H-.006][:, :2]
        if len(rim) < 40:
            row["no"] = "no rim"
            continue
        rng, best = np.random.default_rng(0), None
        for _ in range(200):
            o, r = _circle(rim[rng.integers(len(rim), size=3)])
            if .022 < r < .070:
                e = np.abs(np.linalg.norm(rim-o, axis=1)-r) < .0035
                if best is None or e.sum() > best.sum():
                    best = e
        if best is None or best.sum() < .55*len(rim):
            row["no"] = "rim is not round"
            continue
        o, r = _circle(rim[best])
        d = rim[best]-o
        turn = np.sort(np.arctan2(d[:, 1], d[:, 0]))
        gap = float(np.max(np.diff(np.r_[turn, turn[0]+2*np.pi])))
        R = float(np.quantile(np.linalg.norm(d, axis=1), .95))
        row.update(radius=R, rim_gap=float(np.rad2deg(gap)))
        if gap > 2.2:
            row["no"] = "rim not seen all round"
            continue
        inner = np.linalg.norm(q[:, :2]-o, axis=1) < .6*R
        row["inside"] = [int(inner.sum()), *np.round(np.quantile(q[inner][:, 2]-tz, [.05, .5]), 3).tolist()] if inner.any() else None
        if (q[inner][:, 2]-tz > H-.012).sum() > 15:      # a lid; an open mug shows nothing there, or its floor
            row["no"] = "not hollow"
            continue
        # Handle: beyond the wall. The foot of a mug can be wider than its rim, so the limit is taken per direction.
        f = q[:, :2]-o
        rho, phi = np.linalg.norm(f, axis=1), np.arctan2(f[:, 1], f[:, 0])
        out_ = rho > R+.007
        if out_.sum() < 15:
            row["no"] = "handle not seen"
            continue
        v = np.exp(1j*phi[out_])*(rho[out_]-R)
        for _ in range(3):                          # the densest direction
            ang = float(np.angle(v.sum()))
            near = np.abs(np.angle(np.exp(1j*(phi[out_]-ang)))) < .6
            v = np.where(near, v, 0)
        ang = float(np.angle(v.sum()))
        side = np.abs(np.angle(np.exp(1j*(phi-ang)))) < .5
        hand = q[out_ & side]
        reach = float(np.quantile(rho[out_ & side], .97))
        lo, hi = np.quantile(hand[:, 2]-tz, [.03, .97])
        row.update(handle_deg=float(np.rad2deg(ang)), reach=reach, handle_z=[float(lo), float(hi)])
        if not .012 < reach-R < .065:
            row["no"] = "handle size"
            continue
        # The outer bar is about 9 mm thick; the hole lies between it and the wall. Its height is the middle of the mug
        # unless both ends of the handle are seen.
        level = float((lo+hi)/2) if hi-lo > .4*H else .5*H
        out.append(Mug(o, R, H, ang, reach, float((R+max(R+.012, reach-.009))/2), level, mask))
    return out


def model(mug, table):
    """Outline points of the mug in its own frame: origin on the table under the axis, x along the handle, z up. Handle apart."""
    t = np.linspace(0, 2*np.pi, 24, endpoint=False)
    ring = np.c_[np.cos(t), np.sin(t)]*mug.radius
    wall = np.concatenate([np.c_[ring, np.full(24, h)] for h in np.linspace(.0, mug.height, 7)])
    half = max(.015, min(.5*mug.height-.008, .030))
    s = np.linspace(-1, 1, 7)
    bar = np.c_[np.full(7, mug.reach-.004), np.zeros(7), mug.level+s*half]
    x = np.linspace(mug.radius, mug.reach-.004, 4)
    arms = np.concatenate([np.c_[x, np.zeros(4), np.full(4, mug.level+k*half)] for k in (-1, 1)])
    return wall, np.r_[bar, arms]


def stand(rod, table):
    """Points of the stand the mug must not run into: the pole all round, the foot plate left to the depth image."""
    t = np.linspace(0, 2*np.pi, 12, endpoint=False)
    h = np.arange(0, .42, .01)
    return np.concatenate([np.c_[rod.pole+rod.pole_r*np.c_[np.cos(t), np.sin(t)], np.full(12, table+k)] for k in h])


def frame(mug, table):
    M = np.eye(4)
    a = mug.angle
    M[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    M[:3, 3] = [*mug.centre, table]
    return M


def hangs(mug, rod, table, count=36):
    """Attitudes of the mug with the hole along the rod, and how deep each can go before something but the handle is met."""
    wall, bar = model(mug, table)
    pole = cKDTree(stand(rod, table))
    L = float(np.linalg.norm(rod.root-rod.tip))
    line = rod.tip+np.linspace(0, L, 20)[:, None]*rod.way
    out = []
    hole = np.array([mug.hole, 0., mug.level])
    for sign in (1, -1):                            # mug frame y looks along or against the rod
        y = sign*rod.way
        e1 = np.cross(y, UP)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(y, e1)
        for t in np.linspace(0, 2*np.pi, count, endpoint=False):
            x = np.cos(t)*e1+np.sin(t)*e2
            R = np.stack([x, y, np.cross(x, y)], 1)
            deep = None
            for s in np.linspace(.35, .95, 7)*L:
                P = rod.tip+s*rod.way
                o = P-R @ hole
                w = wall @ R.T+o
                b = bar @ R.T+o
                if pole.query(w)[0].min() < .008 or pole.query(b)[0].min() < .005 or w[:, 2].min() < table+.02:
                    break
                k = np.linalg.norm(w[:, None]-line[None], axis=2).min()
                if k < rod.thick/2+.002:
                    break
                deep = float(s)
            if deep is None:
                continue
            down = x[2]                            # after letting go the body hangs below the handle
            out.append((deep/L, down, R, hole, deep))
    return sorted(out, key=lambda v: -(v[0]+.25*v[1]))


def grips(mug):
    """Pinches of the rim wall in the mug's frame, away from the handle. x of the hand goes down into the mug's wall."""
    out = []
    for deg in range(50, 311, 20):
        a = np.deg2rad(deg)
        r = np.array([np.cos(a), np.sin(a), 0.])
        for lean in (0., .30, -.30):
            x = -np.cos(lean)*UP+np.sin(lean)*r         # lean > 0: the hand comes from the inside of the mug
            for half in (1., -1.):
                out.append((c.axes(x, half*r), r*(mug.radius-.0025)+UP*(mug.height-DEEP), deg, lean))
    return out


def reach(hand, Ms, G, table):
    """Hand poses for a list of mug frames and one grip, with the joint solutions."""
    X = np.array([M[:3, :3] @ G[1]+M[:3, 3] for M in Ms])
    Y = np.array([M[:3, :3] @ G[0] for M in Ms])
    q, good = c.solve(hand, X, Y, table)
    return X, Y, q, good


def pose(R, o):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, o
    return M


def plan(obs, p, live, mug, rod, start, hands, state, log, limit=6., at_table=True):
    """Best grip, attitude and way for hanging from this place. start is the mug's frame on the table."""
    from time import perf_counter
    t0, table = perf_counter(), obs.table_z
    att = hangs(mug, rod, table, 24)
    log.update(attitudes=len(att), tried=0, reasons={})

    def no(why):
        log["reasons"][why] = log["reasons"].get(why, 0)+1
    use = live & (p[..., 2] > table+.006) & ~mug.mask
    near = p[use]
    tree = cKDTree(np.r_[near, stand(rod, table), rod.tip+np.linspace(0, 1, 15)[:, None]*(rod.root-rod.tip)])
    whole = cKDTree(p[live & (p[..., 2] > table+.006)]) if at_table else tree
    G = grips(mug)
    outline = c.body(.030)                              # nearly closed on a wall
    opened = c.body(2*c.OPEN)
    wall, bar = model(mug, table)
    up = pose(np.eye(3), [0, 0, .09])
    ends = [pose(a[2], rod.tip+a[4]*rod.way-a[2] @ a[3]) for a in att]
    best = None
    for hand in hands:
        P0, R0 = state[hand]
        other = obs.arms["left" if hand == "right" else "right"].xyz
        for g in G:
            # On the table: from above, taking hold, up.
            X, Y, q, good = reach(hand, [start, up @ start], g, table)
            if not good.any(1).all():
                no("mug out of reach")
                continue
            X1, Y1, _, fine = reach(hand, ends, g, table)
            idx = np.flatnonzero(fine.any(1))
            if not len(idx):
                no("rod out of reach")
                continue
            if c.clear(X[:1], Y[:1], opened, tree, .004) < 0:
                no("something beside the mug")
                continue
            for j in idx:
                a = att[j]
                log["tried"] += 1
                if best is not None and perf_counter()-t0 > limit:
                    break
                L = float(np.linalg.norm(rod.root-rod.tip))
                steps = np.array([-.045, -.02, .25*a[4], .6*a[4], a[4]])
                Ms = [pose(a[2], rod.tip+s*rod.way-a[2] @ a[3]) for s in steps]
                X2, Y2, _, g2 = reach(hand, Ms, g, table)
                if not g2.any(1).all():
                    no("threading out of reach")
                    continue
                if c.clear(X2, Y2, outline, tree, .004) < 0 or np.linalg.norm(X2-other, axis=1).min() < .13:
                    no("hand meets the stand")
                    continue
                # From above the table to in front of the tip, turning on the way. Off to the side first if the straight way is blocked.
                for via in ((), (.5,)):
                    A, B = up @ start, Ms[0]
                    mid = []
                    for v in via:
                        T = c.slerp(A[:3, :3], B[:3, :3], [v])[0]
                        o = (A[:3, 3]+B[:3, 3])/2-.08*np.r_[rod.way[:2], 0]/max(.3, np.linalg.norm(rod.way[:2]))+.04*UP
                        mid.append(pose(T, o))
                    way, last = [], A
                    for b in [*mid, B]:
                        xs, ys = c.line(last[:3, :3] @ g[1]+last[:3, 3], last[:3, :3] @ g[0], b[:3, :3] @ g[1]+b[:3, 3], b[:3, :3] @ g[0])
                        way += list(zip(xs, ys))
                        last = b
                    W, V = np.array([w[0] for w in way]), np.array([w[1] for w in way])
                    qs, gs = c.solve(hand, np.r_[X, W, X2[1:]], np.r_[Y, V, Y2[1:]], table)
                    if not gs.any(1).all():
                        no("way out of reach")
                        continue
                    joint = c.path(qs, gs, None, 1.7)
                    if joint is None:
                        no("no continuous arm motion")
                        continue
                    # The carried mug: its points relative to the hand, against the stand.
                    rel = np.r_[wall, bar]
                    inv = [(g[0].T @ (rel-g[1]).T).T]
                    cloud = np.einsum("nij,bj->nbi", V[:-1], inv[0])+W[:-1][:, None] if len(W) > 1 else np.zeros((0, 1, 3))
                    if len(cloud) and tree.query(cloud.reshape(-1, 3))[0].min() < .006 or c.clear(W, V, outline, tree, .006) < 0:
                        no("something in the way")
                        continue
                    break
                else:
                    continue
                cost = joint[0]+2.*(1-a[4]/L)-.8*a[1]+.4*abs(g[3])
                if best is not None and cost >= best["cost"]:
                    continue
                stops = None
                if at_table:
                    from face6 import approach
                    stops = approach(hand, P0, R0, X[0]-.075*Y[0][:, 0], Y[0], table, whole, opened)
                    if stops is None:
                        no("no free way to the mug")
                        continue
                best = dict(cost=float(cost), hand=hand, X=X, Y=Y, way=way, X2=X2[1:], Y2=Y2[1:], stops=stops, grip=g,
                            note=dict(hand=hand, grip_deg=g[2], lean=g[3], depth=a[4]/L, up=a[1], cost=float(cost), via=len(via)))
    log["seconds"] = perf_counter()-t0
    if best is not None:
        log["choice"] = best["note"]
    return best


def asked(text):
    """(set it down in the middle first, hand for that, hand for hanging) as the sentence says."""
    s = c.words(text)
    first = bool(re.search(r"\b(?:center|centre|middle|centrally|down|back|place it|set it|put it)\b", s))
    cut = re.search(r"\b(?:hang|hangs|hook|attach|secure)\b|\b(?:move|transfer|place|put) (?:it )?(?:on|onto|to)\b", s)
    head = s[:cut.start()] if cut else s
    tail = s[cut.start():] if cut else ""
    named = re.findall(r"\b(left|right) (?:hand|arm|gripper)\b", head)
    late = re.findall(r"\b(left|right) (?:hand|arm|gripper)\b", tail)
    if len(named) == 2:                                 # "... and with the right arm hang it"
        return first, named[0], named[1]
    if named and re.search(r"\bwith the "+named[0]+r" arm $", head) and not re.match(r"with", s):
        return first, None, named[0]
    return first, named[0] if named else None, late[0] if late else None


def middle(obs, p, live, mug, home):
    """A free place between the hands, a little in front of them."""
    from face6 import ahead
    f = ahead(obs.arms)
    side = np.array([f[1], -f[0]])
    m = (home["left"][0][:2]+home["right"][0][:2])/2
    q = p[live & (p[..., 2] > obs.table_z+.006) & ~mug.mask]
    room = mug.reach+.035
    for out in (.07, .10, .04):
        for x in (0., -.04, .04, -.08, .08):
            o = m+out*f+x*side
            if not len(q) or np.linalg.norm(q[:, :2]-o, axis=1).min() > room:
                return o
    return None


def shift(obs, p, live, mug, spot, toward, hands, state, log):
    """Carry the standing mug to spot and turn it on the way."""
    table = obs.table_z
    use = live & (p[..., 2] > table+.006)
    tree, whole = cKDTree(p[use & ~mug.mask]) if (use & ~mug.mask).any() else None, cKDTree(p[use])
    start = frame(mug, table)
    log["reasons"] = {}

    def no(why):
        log["reasons"][why] = log["reasons"].get(why, 0)+1
    best, rows = None, []
    opened = c.body(2*c.OPEN)
    q = p[use & ~mug.mask]
    d = spot-mug.centre
    t = np.clip((q[:, :2]-mug.centre) @ d/max(1e-9, d @ d), 0, 1)
    lane = np.linalg.norm(q[:, :2]-mug.centre-t[:, None]*d, axis=1) < mug.reach+.02
    over = float(np.clip(np.quantile(q[lane, 2], .995)-table+.02, .04, .14)) if lane.any() else .04
    for hand in hands:
        for g in grips(mug):
            if g[3] != 0.:
                continue
            for end in toward:
                turn = float((end-mug.angle+np.pi) % (2*np.pi)-np.pi)
                n = max(1, int(np.ceil(max(abs(turn)/.45, np.linalg.norm(d)/.10))))
                Ms = [start]
                for u in np.linspace(0, 1, n+1):
                    a = mug.angle+turn*u
                    M = np.eye(4)
                    M[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
                    M[:3, 3] = [*(mug.centre+d*u), table+over]
                    Ms.append(M)
                down = Ms[-1].copy()
                down[2, 3] = table+.004
                Ms += [down]
                X, Y, qs, good = reach(hand, Ms, g, table)
                X = np.r_[X, X[-1:]+[[0, 0, .11]]]
                Y = np.r_[Y, Y[-1:]]
                qs, good = c.solve(hand, X, Y, table)
                if not good.any(1).all():
                    no("out of reach")
                    continue
                joint = c.path(qs, good, None, 1.7)
                if joint is None:
                    no("no continuous arm motion")
                    continue
                if c.clear(X[:1], Y[:1], opened, tree, .004) < 0:
                    no("something beside the mug")
                    continue
                other = obs.arms["left" if hand == "right" else "right"].xyz
                if np.linalg.norm(X-other, axis=1).min() < .12:
                    no("other hand in the way")
                    continue
                rows.append((float(joint[0]+.5*abs(turn)), hand, X, Y, dict(hand=hand, grip_deg=g[2], turn_deg=float(np.rad2deg(turn)), over=over)))
    from face6 import approach
    for cost, hand, X, Y, note in sorted(rows, key=lambda r: r[0]):         # the way to the mug only for the best ones
        stops = approach(hand, *state[hand], X[0]-.075*Y[0][:, 0], Y[0], table, whole, opened)
        if stops is not None:
            best = dict(cost=cost, hand=hand, X=X, Y=Y, stops=stops, note=note)
            break
        no("no free way to the mug")
    if best is not None:
        log["choice"] = best["note"]
    return best


def take(move, hand, stops, X, R, d):
    for i, (x, r) in enumerate(stops):
        move.go(hand, x, r, 1., "approach", tolerance=.006 if i+1 == len(stops) else .02, allow=.03)
    move.go(hand, X, R, 1., "lower", tolerance=.004, allow=.012)
    width = move.go(hand, X, R, 0., "grasp", dwell=3)
    if move.done:
        return
    d["grip_mm"] = 90*width
    if width < .02 or 90*width > 30:
        drop(move, hand, "no wall between the pads")


def drop(move, hand, why):
    x, r, _ = move.state(hand)
    move.go(hand, x, r, 1., "release", dwell=2, allow=.05)
    move.go(hand, x-.09*r[:, 0], r, 1., "retract", allow=.06)
    raise Missed(why)


def leave(move, hand, memory):
    home, Rh = memory["home"][hand]
    try:
        move.go(hand, home, Rh, 1., "clear", tolerance=.02, tries=8, allow=9.)
    except PlanningError:
        pass


def attempt(env, obs, move, d, plans, planner, look, memory):
    p, ok = c.cloud(obs)
    live = ok & ~c.own_hands(obs, p)
    d.update(rods=[], mugs=[])
    if "rod" not in memory:
        found = rods(obs, p, live, d["rods"])
        need(found, "no stand with a rod")
        need(len(found) == 1, "several stands")
        memory["rod"] = found[0]
    rod = memory["rod"]
    found = mugs(obs, p, live, d["mugs"])
    if look and memory.get("size"):
        found = [m for m in found if abs(m.radius-memory["size"]) < .010]
    need(found, "no mug standing with its handle in view")
    if len(found) > 1:
        box = c.ask(planner, obs, "grab the mug", plans, move.tracked, env)
        h, w = found[0].mask.shape

        def share(m):
            if box is None:
                return 0.
            y, x = np.nonzero(m.mask)
            return float(np.mean((x*1000/w >= box[0]) & (x*1000/w <= box[2]) & (y*1000/h >= box[1]) & (y*1000/h <= box[3])))
        found.sort(key=lambda m: -share(m))
        need(share(found[0]) > .5 and share(found[1]) < .3, "several mugs")
    mug = found[0]
    memory["size"] = mug.radius
    d.update(mug=dict(centre=mug.centre.tolist(), radius=mug.radius, height=mug.height, handle_deg=float(np.rad2deg(mug.angle)), reach=mug.reach, level=mug.level),
             rod=dict(tip=rod.tip.tolist(), root=rod.root.tolist(), pole=rod.pole.tolist()))
    state = {h: move.state(h)[:2] for h in c.HANDS}
    first, one, two = asked(obs.instruction)
    if first and MIDDLE and not memory.get("moved"):
        spot = middle(obs, p, live, mug, memory["home"])
        if spot is not None:
            # Any direction from which the camera sees the handle, not behind the mug. The planner prefers the smallest turn.
            view = np.arctan2(*(spot-obs.camera.T[:2, 3])[::-1])
            to = [view+a for a in np.deg2rad([-90., 90., 135., 180., -135.])]
            e = d["set_down"] = {}
            b = shift(obs, p, live, mug, spot, to, [one] if one else list(c.HANDS), state, e)
            if b is not None:
                hand, X, Y = b["hand"], b["X"], b["Y"]
                take(move, hand, b["stops"], X[0], Y[0], d)
                if move.done:
                    return True
                for i, (x, r) in enumerate(zip(X[1:-2], Y[1:-2])):
                    width = move.go(hand, x, r, 0., "transport" if i else "lift", tolerance=.010, allow=.03)
                    if move.done:
                        return True
                    if width < .02:
                        drop(move, hand, "mug lost on the way")
                move.go(hand, X[-2], Y[-2], 0., "place", tolerance=.004, allow=.02)
                move.go(hand, X[-2], Y[-2], 1., "release", dwell=2, allow=.02)
                move.go(hand, X[-1], Y[-1], 1., "retract", allow=.05)
                leave(move, hand, memory)
                memory["moved"] = True
                return move.done
    hands = [two] if two else ["right", "left"]
    b = plan(obs, p, live, mug, rod, frame(mug, obs.table_z), hands, state, d, 3.5 if not env.steps else 8.)
    if b is None and two:
        b = plan(obs, p, live, mug, rod, frame(mug, obs.table_z), ["left" if two == "right" else "right"], state, d, 8.)
    need(b is not None, "no arm motion: "+(max(d["reasons"], key=d["reasons"].get) if d["reasons"] else "none"))
    hand, X, Y = b["hand"], b["X"], b["Y"]
    take(move, hand, b["stops"], X[0], Y[0], d)
    if move.done:
        return True
    for i, (x, r) in enumerate([(X[1], Y[1]), *b["way"]]):
        width = move.go(hand, x, r, 0., "turn" if i else "lift", tolerance=.008, allow=.03, tries=8)
        if move.done:
            return True
        if width < .02:
            drop(move, hand, "mug lost on the way")
    memory["moved"] = True
    # Over the tip and along the rod. Where it is blocked, back out and try a little beside.
    P, V = np.r_[b["way"][-1][0][None], b["X2"]], np.r_[b["way"][-1][1][None], b["Y2"]]
    e1 = np.cross(rod.way, UP)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(rod.way, e1)
    tries = d["threading"] = []
    threaded = False
    for a in (0*e1, .008*e1, -.008*e1, .008*e2, -.008*e2):
        depth, blocked = 0, False
        for i, (x, r) in enumerate(zip(P+a, V)):
            width = move.go(hand, x, r, 0., "thread", tolerance=.005, allow=.30)
            if move.done:
                return True
            if move.log[-1]["error_m"] > .012:
                blocked = True
                break
            depth = i
        tries.append(dict(side=a.tolist(), reached=depth, of=len(P)-1, blocked=blocked))
        if width < .02:
            drop(move, hand, "mug lost at the rod")
        if not blocked or depth >= 3:                    # past the tip and well on it
            threaded = True
            break
        x, r, _ = move.state(hand)
        move.go(hand, x-.03*rod.way, V[0], 0., "back", tolerance=.008, allow=.30)
        move.go(hand, P[0]+a, V[0], 0., "back", tolerance=.008, allow=.30)
        if move.done:
            return True
    need(threaded, "the handle does not go over the rod")
    x, r, _ = move.state(hand)
    move.go(hand, x, r, 1., "release", dwell=2, allow=.05)
    if move.done:
        return True
    move.go(hand, x-.09*r[:, 0], r, 1., "retract", allow=.10)
    if move.done:
        return True
    leave(move, hand, memory)
    return move.done


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"] = []
        memory = dict(home={h: move.state(h)[:2] for h in c.HANDS})
        frame_ = obs
        for look in range(6):
            if look:
                frame_ = env.observe()
            if save_frame:
                save_frame(look, frame_)
            d = {}
            detail["looks"].append(d)
            try:
                if attempt(env, frame_, move, d, plans, planner, look, memory):
                    return
            except Missed as e:
                d["missed"] = str(e)
        raise PlanningError(detail["looks"][-1].get("missed", "not hung"))
    import tools6
    return tools6.session(env, obs, "mug", run)
