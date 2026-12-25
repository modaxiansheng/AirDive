"""Turn a standing sign until its hidden side faces the robot, then put it down again.

The sign is found by shape: a thin, level, high edge (the plate) in front of or behind a low foot. The plate direction comes from
that edge, "towards you" is square to the line between the two robot shoulders, on the robot's side. The sentence asks for a turn
until the side is seen, so the side that is turned away now is the one meant. The hand pinches the top edge from above, lifts,
turns about the vertical, sets the foot down at the height it was taken from, lets go, looks again and corrects what is left.

Every pose is solved in the arm model before the first command. Never run in a simulator.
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

NOUN = r"\b(?:sign|signs|signboard|paymentsign|qr ?code board|qrcode ?board|placard|payment logo|payment board|payment stand|payment code|qr stand|stand for payments|stand with angled display|panel for qr code scan)\b"
FACE = r"\b(?:qr ?code|qr|code|front|face|facing)\b"
VERB = r"\b(?:rotate|rotates|rotating|rotated|turn|turns|turning|spin|face|faces|facing|orient|orients|orienting|angle|point|adjust)\b"
ROTATE = r"\b(?:rotate|rotates|rotating|rotated|turn|turns|turning|spin|adjust)\b"
BACK = r"\b(?:put|puts|place|set|lower|lay)\b[^,;]*\b(?:back|down)\b"
YOU = r"\b(?:to|toward|towards|facing|face)(?: directly)? you\b"
OTHER = r"\b(?:not|never|without|away|(?<!code )scan|scanner|both|stack|pour|box|basket|left side|right side)\b"
INSERT = .016           # pinch point below the edge; the pads end 8 mm deeper
GAP = .046              # distance of the pads on the way in and out
CLEAR = .010            # free space around the sign where it is set down
GOOD = np.deg2rad(3.)   # residual turn that is left alone


def select(text):
    """A sign whose code or front must be turned to be seen, or any object to be turned (towards you) and put back."""
    s = c.words(text)
    if re.search(OTHER, s):
        return False
    sign = bool(re.search(NOUN, s))
    if re.search(VERB, s) and re.search(FACE, s) and (sign or re.search(r"\bqr ?code\b", s)):
        return True
    return bool(re.search(ROTATE, s) and re.search(BACK, s) and (sign or re.search(YOU, s)))


def named(text):
    """What to call it in the one question to the model."""
    return "payment sign"


@dataclass
class Sign:
    mask: np.ndarray
    pts: np.ndarray         # visible points of the whole sign
    edge: np.ndarray        # middle of the visible top edge
    along: np.ndarray       # unit, horizontal, along the edge
    normal: np.ndarray      # unit, horizontal, square to the plate, pointing to the side the camera sees
    length: float
    top: float              # height of the edge above the table
    tilt: float             # inclination of the plate, + when the edge leans to the side of the camera
    cut: bool               # touches the border of the picture


def _line(xy):
    """Direction and centre of a thin row of points, outliers dropped once."""
    use = np.ones(len(xy), bool)
    for _ in range(3):
        m = xy[use].mean(0)
        _, v = np.linalg.eigh(np.cov((xy[use]-m).T))
        off = np.abs((xy-m) @ v[:, 0])
        use = off < max(.003, 2.5*np.median(off[use]))
    return m, v[:, 1], v[:, 0], use


def zq_all(z, m):
    return np.where(m, z, 9.)


def _side(m, p, size):
    """Direction of the longest straight side of a flat part, sides on the border of the picture left out."""
    y, x = np.nonzero(m)
    if len(x) < 60:
        return None
    hull = cv2.convexHull(np.c_[x, y].astype("int32"))[:, 0]
    hull = cv2.approxPolyDP(hull.astype("float32")[:, None], 1.5, True)[:, 0].astype(int)
    best, angle_ = .04, None
    for a, b in zip(hull, np.roll(hull, -1, 0)):
        if any(a[i] == b[i] and a[i] in (0, size[i]-1) for i in (0, 1)):
            continue
        v = p[b[1], b[0]][:2]-p[a[1], a[0]][:2]
        if np.linalg.norm(v) > best:
            best, angle_ = float(np.linalg.norm(v)), float(np.arctan2(v[1], v[0]))
    return angle_


def find(obs, log, footless=False):
    """Every standing plate with a foot, best shape first. footless: after the turn the plate hides the foot."""
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    h, w = ok.shape
    hands = c.own_hands(obs, p)
    use = ok & (z > .004) & (z < .26) & ~hands
    for axis in (0, 1):                             # a jump in depth separates the plate from what stands behind it
        jump = np.abs(np.diff(obs.camera.depth, axis=axis)) > .16
        use &= ~np.pad(jump, ((0, 1), (0, 0)) if axis == 0 else ((0, 0), (0, 1)))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(use.astype("uint8"))
    out, camera = [], obs.camera.T[:2, 3]
    for k in range(1, n):
        x, y, dx, dy, count = stat[k]
        if count < 200:
            continue
        m = lab == k
        q, zq = p[m], z[m]
        top = float(np.quantile(zq, .995))
        note = dict(box=[int(v) for v in (x, y, x+dx, y+dy)], top=round(top, 3))
        log.append(note)
        if not .06 < top < .20:
            note["no"] = "height"
            continue
        crest = q[zq > top-.008]
        mid, along, normal, inside = _line(crest[:, :2])
        s = (crest[inside, :2]-mid) @ along
        length, width = float(np.ptp(s)), float(np.ptp((crest[inside, :2]-mid) @ normal))
        note.update(edge=round(length, 3), width=round(width, 3), loose=round(1-inside.mean(), 2))
        cut = x <= 1 or y <= 1 or x+dx >= w-1 or y+dy >= h-1
        if cut and .012 < length < .06 and width < .016 and inside.mean() > .8:
            # Only the end of the edge is in the picture: a few pixels give no direction, the straight sides of the foot do.
            side = _side(m & (zq_all(z, m) < .035), p, (w, h))
            if side is not None:
                turn = (np.arctan2(along[1], along[0])-side+np.pi/4) % (np.pi/2)-np.pi/4     # the foot is a rectangle
                a = np.arctan2(along[1], along[0])-turn
                along, normal = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                s = (crest[inside, :2]-mid) @ along
                note["direction"] = "foot"
        if length < (.012 if "direction" in note else .035) or width > .016 or inside.mean() < .8:
            note["no"] = "no thin level edge"
            continue
        if normal @ (camera-mid) < 0:
            normal = -normal
        d, a = (q[:, :2]-mid) @ normal, (q[:, :2]-mid) @ along
        near = np.abs(a-np.median(s)) < length/2+.03
        foot = near & (zq < .035)
        reach = float(np.quantile(d[foot], .95)) if foot.sum() > 20 else 0.
        spread = float(np.ptp(a[foot])) if foot.sum() > 20 else 0.
        note.update(foot=round(reach, 3), foot_width=round(spread, 3))
        if not footless and (not .012 < reach < .13 or spread < .5*length):
            note["no"] = "no foot"
            continue
        # The plate itself: for every height the points farthest from the camera, a straight line up to the edge.
        rows = [(np.quantile(d[b], .1), zq[b].mean()) for lo in np.arange(top-.045, top-.004, .006)
                for b in [near & (zq >= lo) & (zq < lo+.006)] if b.sum() >= 8]
        tilt = 0.
        if len(rows) >= 4:
            r = np.array(rows)
            slope, off = np.polyfit(r[:, 1], r[:, 0], 1)
            if np.abs(np.polyval((slope, off), r[:, 1])-r[:, 0]).max() < .003:
                tilt = float(np.clip(np.arctan(slope), -.45, .45))
        edge = np.r_[mid+along*(s.max()+s.min())/2, obs.table_z+top]
        note.update(tilt_deg=round(np.degrees(tilt), 1), cut=bool(cut))
        out.append(Sign(m, q, edge, np.r_[along, 0.], np.r_[normal, 0.], length, top, tilt, bool(cut)))
    out.sort(key=lambda g: -(g.length-.05*g.cut))
    return out


def toward():
    """Horizontal unit vector from the table to the robot: square to the line between the shoulders."""
    a, b = (c.robot().hands[k].base_p[:2] for k in c.HANDS)
    e = (b-a)/np.linalg.norm(b-a)
    v = np.array([e[1], -e[0]])
    home = np.mean([c.robot().hands[k].home[:2] for k in c.HANDS], 0)
    return np.r_[-v if v @ (home-(a+b)/2) > 0 else v, 0.]


def angle(a, b):
    """Signed turn about the vertical from a to b."""
    return float(np.arctan2(a[0]*b[1]-a[1]*b[0], a[:2] @ b[:2]))


def turned(v, t):
    return Rotation.from_rotvec(t*UP).apply(v)


def spots(obs, g, grip, turn, others, floor):
    """Where the turned sign can stand: the free place nearest to where it was."""
    arm = (g.pts-grip)[:, :2]
    k = np.linspace(0, len(arm)-1, min(500, len(arm))).astype(int)
    # The far side of the foot is hidden behind the plate; mirror what is seen by the thickness of the plate.
    rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    shape = arm[k] @ rot.T
    h, w = obs.camera.depth.shape
    out = []
    for r in (0., .03, .06, .09, .12, .16):
        for t in ([0.] if r == 0 else np.linspace(0, 2*np.pi, 12, endpoint=False)):
            goal = grip[:2]+r*np.array([np.cos(t), np.sin(t)])
            x = np.c_[shape+goal, np.full(len(shape), obs.table_z)]
            px = c.pixel(obs.camera, x)
            inside = ((px > 4) & (px < [w-5, h-5])).all(1).mean()
            if others is not None and others.query(shape+goal)[0].min() < CLEAR:
                continue
            if floor is not None and np.quantile(floor.query(shape+goal)[0], .9) > .03 and r > 0:
                continue                            # no table seen there
            out.append((r+.10*(1-inside), goal))
    out.sort(key=lambda v: v[0])
    return out[:14]


def grips(g):
    """Places on the edge, middle first, where both pads find free air and plate between them."""
    rel = g.pts-g.edge
    a, d, z = rel @ g.along, rel @ g.normal, rel[:, 2]
    z0 = g.edge[2]
    side = max(0., g.length/2-.012)
    out = []
    for s in sorted({0., .012, -.012, .025, -.025, .04, -.04, .055, -.055}, key=abs):
        if abs(s) > side:
            continue
        zone = (np.abs(a-s) < .012) & (z > -INSERT-.012)
        lean = np.tan(g.tilt)*z
        blocked = zone & (d-lean > .009)            # struts or a rim on the side the camera sees
        if blocked.sum() < 4:
            out.append(g.edge+s*g.along-INSERT*(UP+np.tan(g.tilt)*g.normal))
    return out


def plan(obs, g, front, state, hands, log):
    """Whole motion or a refusal. front: horizontal unit vector the wanted side looks to now."""
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    own = cv2.dilate(g.mask.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    solid = ok & (z > .006) & ~c.own_hands(obs, p)
    rest = p[solid & ~own]
    tree3 = cKDTree(rest) if len(rest) else None
    tree2 = cKDTree(rest[:, :2]) if len(rest) else None
    flat = p[ok & (np.abs(z) < .006)][::7, :2]
    floor = cKDTree(flat) if len(flat) > 50 else None
    turn = angle(front, toward())
    outline = c.body(GAP)
    low_lift = max(.07, min(.12, .03+g.top*.5))
    best, t0, why = None, perf_counter(), {}
    wide = float(np.linalg.norm(g.pts[:, :2]-g.edge[:2], axis=1).max())+.02

    def raised(a, b):
        """Lift at which the turning sign passes over everything between two places."""
        if not len(rest):
            return low_lift
        ab = b[:2]-a[:2]
        t = np.clip((rest[:, :2]-a[:2]) @ ab/max(ab @ ab, 1e-9), 0, 1)
        under = np.linalg.norm(rest[:, :2]-a[:2]-t[:, None]*ab, axis=1) < wide
        return max(low_lift, float(rest[under, 2].max()-obs.table_z)+.02) if under.any() else low_lift
    down = -(UP*np.cos(g.tilt)+g.normal*np.sin(g.tilt))

    def no(reason):
        why[reason] = why.get(reason, 0)+1
    places = grips(g)
    need(places, "nothing to pinch on the edge")
    for hand in hands:
        p0, R0 = state[hand]
        for swing in np.deg2rad([0., 20., -20., 40., -40.]):
            if best is not None and (best["swing"] == 0 or perf_counter()-t0 > 1.5):
                break
            ap = np.cos(swing)*down+np.sin(swing)*g.along
            for half in (1., -1.):
                R = c.axes(ap, half*g.normal)
                for grip in places[:4]:
                    if best is not None and best["swing"] == abs(swing) and best["hand"] == hand and best["shift"] <= np.linalg.norm(grip-places[0]):
                        break
                    pre = grip-.075*R[:, 0]
                    q, good = c.solve(hand, np.stack([pre, grip, grip+low_lift*UP]), np.repeat(R[None], 3, 0), obs.table_z)
                    if not good.any(1).all():
                        no("edge out of reach")
                        continue
                    if c.clear(np.stack([pre, grip]), np.repeat(R[None], 2, 0), outline, tree3, .006) < 0:
                        no("something beside the sign")
                        continue
                    for cost, goal in spots(obs, g, grip, turn, tree2, floor):
                        done, lift = False, raised(grip, goal)
                        for way in (turn, turn-np.sign(turn)*2*np.pi):
                            t = np.linspace(0, 1, max(2, int(np.ceil(abs(way)/.35))+1))
                            up = np.c_[grip[:2]+t[:, None]*(goal-grip[:2]), np.full(len(t), grip[2]+lift)]
                            Rt = np.stack([Rotation.from_rotvec(way*k*UP).as_matrix() @ R for k in t])
                            low = np.r_[goal, grip[2]+.002]
                            P = np.r_[[pre, grip], up, [low, low-.075*Rt[-1][:, 0]]]
                            M = np.r_[[R, R], Rt, [Rt[-1], Rt[-1]]]
                            q, good = c.solve(hand, P, M, obs.table_z)
                            route = c.path(q, good)
                            if route is None:
                                no("turn out of reach")
                                continue
                            if c.clear(P[-2:], M[-2:], outline, tree3, .006) < 0:
                                no("something beside the new place")
                                continue
                            stops = approach(obs, hand, p0, R0, pre, R, outline, tree3, g)
                            if stops is None:
                                no("no free way to the sign")
                                continue
                            v = 8*cost+.15*route[0]+abs(swing)+4*np.linalg.norm(grip-places[0])
                            if best is None or v < best["value"]:
                                best = dict(value=float(v), hand=hand, stops=stops, R=R, pre=pre, grip=grip, up=up, Rt=Rt, low=low, out=low-.075*Rt[-1][:, 0],
                                            swing=abs(swing), shift=float(np.linalg.norm(grip-places[0])), way=float(way))
                            done = True
                        if done:
                            break
                    if perf_counter()-t0 > 3. and best is not None:
                        break
    log.update(turn_deg=float(np.degrees(turn)), refused=why)
    need(best is not None, "no reachable turn: "+(max(why, key=why.get) if why else "none"))
    log["choice"] = dict(hand=best["hand"], way_deg=float(np.degrees(best["way"])), swing_deg=float(np.degrees(best["swing"])), grip=best["grip"].tolist(), goal=best["low"].tolist())
    return best


def approach(obs, hand, p0, R0, pre, R, outline, tree, g):
    """Straight, or over the top."""
    own = cKDTree(np.r_[g.pts, tree.data]) if tree is not None else cKDTree(g.pts)
    for via in ([], [np.r_[pre[:2], max(p0[2], pre[2])+.03]], [np.r_[p0[:2], max(p0[2], pre[2])+.03], np.r_[pre[:2], max(p0[2], pre[2])+.03]]):
        stops, a, Ra = [], p0, R0
        for b in [*via, pre]:
            X, Y = c.line(a, Ra, b, R)
            if not c.solve(hand, X, Y, obs.table_z)[1].any(1).all() or c.clear(X, Y, outline, own, .004) < 0:
                break
            stops += list(zip(X, Y))
            a, Ra = b, R
        else:
            return stops
    return None


def ranked(found, box, h, w):
    """The model box decides between several; alone, a shape needs no question."""
    if len(found) == 1 or box is None:
        return found
    x0, y0, x1, y1 = np.asarray(box)*[w, h, w, h]/1000

    def value(g):
        y, x = np.nonzero(g.mask)
        inside = ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)).mean()
        area = max(1., (x1-x0)*(y1-y0))
        cover = min(1., (np.ptp(x)+1)*(np.ptp(y)+1)/area)
        return inside*cover
    return sorted(found, key=value, reverse=True)       # stable: equal values keep the order of the shapes


def attempt(env, obs, move, detail, plans, planner, look, known):
    seen = []
    detail["regions"] = seen
    found = find(obs, seen, known is not None)
    need(found, "no standing plate with a foot")
    if known is not None:           # the sign is where it was put
        found = sorted(found, key=lambda g: np.linalg.norm(g.edge[:2]-known[0][:2]))
        need(np.linalg.norm(found[0].edge[:2]-known[0][:2]) < .09, "the sign is not where it was put")
        found = found[:1]
    else:
        box = c.ask(planner, obs, "grab the "+named(obs.instruction), plans, move.tracked, env) if len(found) > 1 else None
        found = ranked(found, box, *obs.camera.depth.shape)
    arm = c.named_arm(obs.instruction)
    state = {k: move.state(k)[:2] for k in c.HANDS}
    detail["signs"] = []
    for g in found:
        # The side the sentence means looks away from the camera at first, and to it once the sign has been turned.
        front = -g.normal if known is None else (g.normal if g.normal @ known[1] > 0 else -g.normal)
        rest = angle(front, toward())
        note = dict(edge=g.edge.tolist(), length=g.length, top=g.top, tilt_deg=float(np.degrees(g.tilt)), to_turn_deg=float(np.degrees(rest)), cut=g.cut)
        detail["signs"].append(note)
        if known is not None and abs(rest) < GOOD:
            detail["kept"] = True
            return None
        near = sorted(c.HANDS, key=lambda k: np.linalg.norm(g.edge[:2]-c.robot().hands[k].home[:2]))
        try:
            b = plan(obs, g, front, state, [arm] if arm else near, note)
            break
        except c.PlanningError as e:        # nothing has moved: the next candidate may have a motion
            note["no"], b = str(e), None
    need(b is not None, detail["signs"][0].get("no", "no motion"))
    hand, R, wide = b["hand"], b["R"], c.command(GAP)
    for i, (x, r) in enumerate(b["stops"]):
        move.go(hand, x, r, wide, "approach", tolerance=.02 if i+1 < len(b["stops"]) else .006, allow=.03)
    move.go(hand, b["grip"], R, wide, "lower", tolerance=.004, allow=.012)
    width = move.go(hand, b["grip"], R, 0., "grasp", dwell=3, allow=.012)
    if move.done:
        return None
    if width < .02:
        move.go(hand, b["grip"], R, wide, "release", dwell=2)
        move.go(hand, b["pre"], R, 1., "retract", allow=.05)
        raise Missed("nothing between the pads")
    detail["grip"] = width
    for i, (x, r) in enumerate(zip(b["up"], b["Rt"])):
        width = move.go(hand, x, r, 0., "lift" if i == 0 else "turn", tolerance=.010, allow=.03)
        if move.done:
            return None
        if width < .02:
            raise Missed("sign lost")
    end = b["Rt"][-1]
    move.go(hand, b["low"], end, 0., "place", tolerance=.004, allow=.02, dwell=2)
    move.go(hand, b["low"], end, wide, "release", tolerance=.006, allow=.03, dwell=3)
    move.go(hand, b["out"], end, wide, "retract", allow=.05)
    move.go(hand, b["out"], end, 1., "open", allow=.05, dwell=2)
    home = c.robot().hands[hand].home
    if not move.done:               # out of the picture before the next look
        try:
            move.go(hand, np.r_[b["out"][:2]*.35+home[:2]*.65, max(b["out"][2]+.03, home[2])], end, 1., "clear", tolerance=.02, allow=.05)
        except c.PlanningError:
            pass
    return b["low"], toward()


class Missed(c.PlanningError):
    pass


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"], known, frame = [], None, obs
        for look in range(3):
            if look:
                frame = env.observe()
            if save_frame and look < 2:
                save_frame(look, frame)
            d = {}
            detail["looks"].append(d)
            try:
                known = attempt(env, frame, move, d, plans, planner, look, known)
            except Missed as e:
                d["missed"] = str(e)
                continue
            if known is None or move.done:
                return
    out = c.session(env, obs, obs.instruction, "turn6", run)
    return out
