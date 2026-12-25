"""Stand a fan on a mat so that it faces the robot.

What is measured, all from one RGB-D frame:
  disc    the highest part is thin in one horizontal direction and wide in the other. Its thin direction is the axis.
  front   the motor sits behind the disc. The side with solid matter at disc height is the back.
  grip    the motor from above, jaws across the axis, clear of the disc.
  mat     the flat patch of the named colour. A side hidden by the fan or by the picture border is completed to a square.
The hand turns the fan by the measured angle on the way. "Facing the robot" is the robot's own straight-ahead direction,
reversed; that direction is square to the line between the two resting hands. After letting go the result is measured
again, and a wrong heading or place is corrected at most twice.
"""
from __future__ import annotations
from dataclasses import dataclass
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree

import contact5 as c
from contact5 import PlanningError, UP, need

LOOKS = 3
YAW_OK, XY_OK = np.deg2rad(5.), .025            # below these a second handling risks more than it corrects


class Missed(PlanningError):
    pass


def select(text):
    s = c.words(text)
    if re.search(r"\b(not|never|without|except|or|away|away from|back to|turn on|switch|off)\b", s.replace("off white", "white")):
        return False
    if not re.search(r"\b(?:fan)\b", s) or not re.search(r"\b(?:mat|pad)\b", s):
        return False
    if len(re.findall(r"\bfan\b", s)) > 1 or len(re.findall(r"\b(?:mat|pad)\b", s)) > 1:
        return False
    return bool(re.search(r"\b(?:on|onto|to) (?:the |a )?(?:\w+ ){0,3}(?:mat|pad)\b", s) and not re.search(r"\b(?:next to|beside|near|left of|right of|under)\b", s) and re.search(r"\b(?:grab|pick|lift|take|use|using|with|put|place|set|position|move)\b", s))


@dataclass
class Fan:
    front: np.ndarray           # horizontal unit vector out of the grille
    centre: np.ndarray          # middle of the footprint on the table
    height: float
    grip: np.ndarray|None       # middle of the motor
    width: float                # motor across the axis
    mask: np.ndarray
    disc: np.ndarray            # middle of the disc, seen from above
    seen_back: bool             # motor seen, otherwise the camera looks straight at the grille and grip is None

    @property
    def heading(self):
        return float(np.arctan2(self.front[1], self.front[0]))


def _spread(v, lo=.03, hi=.97):
    a, b = np.quantile(v, [lo, hi])
    return float(b-a)


def _axis(xy, start):
    """Direction in which these points are thinnest, within 12 degrees of the rectangle direction."""
    t = start+np.deg2rad(np.arange(-12., 12.1, .5))
    s = np.array([_spread(xy @ [np.cos(a), np.sin(a)]) for a in t])
    # Flat minimum: middle of everything close to the best.
    return float(np.mean(t[s <= s.min()+.0006])), float(s.min())


def _normals(p, mask, start, k=2):
    """Everything on a fan is either along its axis or square to it, seen from above. Best such direction for all surfaces."""
    n = np.cross(np.roll(p, -k, 1)-np.roll(p, k, 1), np.roll(p, -k, 0)-np.roll(p, k, 0))
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2*k+1, 2*k+1), np.uint8)).astype(bool)
    n = n[inner]
    n = n[np.isfinite(n).all(1)]
    n = n/np.maximum(1e-12, np.linalg.norm(n, axis=1))[:, None]
    h = np.hypot(n[:, 0], n[:, 1])
    if (h > .5).sum() < 80:
        return None
    ph, h = np.arctan2(n[:, 1], n[:, 0])[h > .5], h[h > .5]
    t = start+np.deg2rad(np.arange(-15., 15.1, .5))
    e = np.abs((ph[None]-t[:, None]+np.pi/4) % (np.pi/2)-np.pi/4)
    return float(t[np.argmax((h*np.exp(-(e/np.deg2rad(5.))**2)).sum(1))])


def _layer(xy, start):
    """Direction in which most points of the disc share one thin layer: its flat face or rim."""
    t = start+np.deg2rad(np.arange(-14., 14.1, .5))
    r = []
    for a in t:
        x = xy @ [np.cos(a), np.sin(a)]
        r.append(np.convolve(np.histogram(x, np.arange(x.min(), x.max()+.001, .001))[0], np.ones(4), "same").max())
    r = np.array(r)
    return float(t[r >= .985*r.max()].mean())


def _near(deg, a):
    """The rectangle direction, modulo a quarter turn, next to a."""
    return a+float((np.deg2rad(deg)-a+np.pi/4) % (np.pi/2)-np.pi/4)


def measure(p, mask, table, camera, log):
    q = p[mask]-[0., 0., table]
    row = dict(pixels=len(q))
    log.append(row)

    def no(why):
        row["no"] = why

    H = float(np.quantile(q[:, 2], .995))
    row["height"] = H
    if not .08 < H < .30:
        return no("height")
    top = q[q[:, 2] > .85*H]
    if len(top) < 60:
        return no("few points")
    _, _, deg = cv2.minAreaRect(top[:, :2].astype(np.float32))
    pick = []
    for k in (0, 1):
        a, thin = _axis(top[:, :2], np.deg2rad(deg)+k*np.pi/2)
        pick.append((thin, a, _spread(top[:, :2] @ [-np.sin(a), np.cos(a)])))
    thin, a, wide = min(pick)
    row.update(thin=thin, wide=wide)
    if not (thin < .045 and wide > .055 and wide > 2.2*thin):
        return no("the top is not a disc")
    # Five separate readings of the same direction. The middle one is used, their spread is recorded.
    low = q[q[:, 2] < .30*H][:, :2].astype(np.float32)
    votes = [a, _near(cv2.minAreaRect(q[:, :2].astype(np.float32))[2], a), _layer(q[q[:, 2] > .33*H][:, :2], a)]
    votes += [_near(cv2.minAreaRect(low)[2], a)] if len(low) > 60 else []
    votes += [v for v in [_normals(p, mask, a)] if v is not None]
    row["votes_deg"] = [round(float(np.rad2deg(v-a)), 1) for v in votes]
    a = float(np.median(votes))
    f = np.array([np.cos(a), np.sin(a)])
    g = np.array([-f[1], f[0]])
    x = q[:, :2] @ f
    y = q[:, :2] @ g
    mid = float(np.mean(np.quantile(x[q[:, 2] > .85*H], [.03, .97])))
    lat = float(np.mean(np.quantile(y[q[:, 2] > .85*H], [.03, .97])))
    level = (q[:, 2] > .45*H) & (np.abs(y-lat) < .035)
    side = [int((level & (s*(x-mid) > .5*thin+.008)).sum()) for s in (1, -1)]
    row["behind"] = side
    seen = max(side) >= 25
    if seen:
        if min(side) > .25*max(side):
            return no("matter on both sides of the disc")
        sign = -1 if side[0] > side[1] else 1        # the front is away from the motor
    else:                                            # a motor on the camera's side would be seen
        away = np.r_[q[:, :2].mean(0)]-camera[:2]
        sign = -1 if f @ away > 0 else 1
    f, x, mid = sign*f, sign*x, sign*mid
    g = np.array([-f[1], f[0]])
    y = q[:, :2] @ g
    lat = float(np.mean(np.quantile(y[q[:, 2] > .85*H], [.03, .97])))
    row["back_seen"] = bool(seen)
    c0, c1 = np.quantile(x, [.005, .995])
    b0, b1 = np.quantile(y, [.005, .995])
    # Footprint: the whole outline seen from above. Its rectangle is square to the axis.
    centre = f*(c0+c1)/2+g*(b0+b1)/2
    disc = f*mid+g*lat
    row.update(front_deg=float(np.rad2deg(np.arctan2(f[1], f[0]))), centre=centre.tolist())
    if not seen:
        return Fan(f, centre, H, None, 0., mask, disc, False)
    # The motor: matter behind the disc at disc height, around the axis.
    m = (x < mid-.5*thin-.008) & (q[:, 2] > .45*H)
    yy = y[m]
    s0, s1 = np.quantile(yy, [.02, .98])
    end = float(np.quantile(x[m], .02))
    deep = mid-.5*thin-end
    cap = float(np.quantile(q[m][:, 2], .97))
    width = float(s1-s0)
    row.update(motor=dict(width=width, length=deep, top=cap))
    if not (.018 < width < .080 and deep > .020 and cap < H-.004):
        return no("motor size")
    r = width/2
    xy = f*(mid-.5*thin-max(.5*deep, min(deep-.012, .030)))+g*(s0+s1)/2
    z = max(cap-r, .5*H)
    row.update(grip=[*xy, z])
    return Fan(f, centre, H, np.r_[xy, table+z], width, mask, disc, True)


def find(obs, log, cut_off=False):
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    live = ok & (z > .012) & (z < .32) & ~c.own_hands(obs, p)
    depth = obs.camera.depth
    h, w = depth.shape
    found = []
    # Connected in the picture, and once more with cuts where the depth jumps, for things that only overlap in the picture.
    cut = np.zeros_like(live)
    cut[1:] |= np.abs(np.diff(depth, axis=0)) > .05
    cut[:, 1:] |= np.abs(np.diff(depth, axis=1)) > .05
    for m in (live, live & ~cut):
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            x, y, a, b, k = st[i]
            if k < 600 or k > .2*h*w or (min(x, y, w-x-a, h-y-b) <= 0 and not cut_off):
                continue
            v = measure(p, lab == i, obs.table_z, obs.camera.T[:3, 3], log)
            if v is not None and not any(np.linalg.norm(v.centre-u.centre) < .03 for u in found):
                found.append(v)
    return found


def _square(obs, mask, fan, log):
    """Centre and side of a square mat from its visible part. A cut side is the one next to the fan's outline or the border."""
    pts, ok = c.cloud(obs)
    p = pts[mask & ok][:, :2]
    log["cut_votes"] = None
    h, w = mask.shape
    rim = cv2.dilate(fan.mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rim[[0, 1, -1, -2]] = True
    rim[:, [0, 1, -1, -2]] = True
    touch = pts[mask & ok & rim][:, :2]
    # The rectangle direction comes from the edges that are not cut.
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ok & ~rim
    e = pts[edge][:, :2]
    if len(touch) >= 3 and len(e) >= 12:
        best = None
        for t in np.deg2rad(np.arange(0., 90., 1.)):
            A = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            v = e @ A.T
            d = np.minimum(np.abs(v-np.quantile(v, .01, 0)), np.abs(v-np.quantile(v, .99, 0))).min(1)
            s = float(np.minimum(d, .006).mean())
            if best is None or s < best[0]:
                best = (s, A)
        A = best[1]
    else:
        t = np.deg2rad(cv2.minAreaRect(p.astype(np.float32))[2])
        A = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    q = p @ A.T
    lo, hi = q.min(0), q.max(0)
    side = float((hi-lo).max())
    for k in (0, 1):
        if hi[k]-lo[k] < .92*side and len(touch):
            v = (touch @ A.T)[:, k]
            low, high = int((v < (lo+hi)[k]/2).sum()), int((v >= (lo+hi)[k]/2).sum())
            log["cut_votes"] = [low, high]
            if max(low, high) >= 3 and max(low, high) > 1.5*min(low, high):
                if high > low:
                    hi[k] = lo[k]+side
                else:
                    lo[k] = hi[k]-side
    return (lo+hi)/2 @ A, side


def mat(obs, fan, log):
    """Centre of the mat and its height."""
    import patch
    try:
        goal, rank = patch.target(obs, obs.instruction, shape=(.10, .10))
        need(goal.match > .12 or goal.raised, "no mat of the named colour")
        mask, rise = goal.mask, goal.height
        log.update(goal=patch.describe(goal), others=[patch.describe(q) for q in rank[1:4]])
    except PlanningError as e:
        # A mat partly behind the fan is no rectangle any more, and one that touches its foot can lean on it, so the detector
        # drops both. Here only low parts next to the fan's outline count: one colour, one plane, tilted 15 degrees at most.
        log["detector"] = str(e)
        pts, ok = c.cloud(obs)
        name = patch.colour_word(obs.instruction)
        rim = cv2.dilate(fan.mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        best, rows = None, []
        z = pts[..., 2]-obs.table_z
        low = ok & (z > .0012) & (z < .016)
        steps = np.zeros(low.shape, np.int16)
        grey = obs.camera.rgb.astype(np.int16)
        for ax in (0, 1):
            g = np.abs(np.diff(grey, axis=ax)).max(2)
            i, j = [slice(None)]*2, [slice(None)]*2
            i[ax], j[ax] = slice(1, None), slice(None, -1)
            steps[tuple(i)] = np.maximum(steps[tuple(i)], g)
        for how, m in [("layer", low & (steps < 40)), *patch.proposals(obs.camera.rgb, pts, ok, obs.table_z, name)]:
            m = cv2.morphologyEx((m & ~fan.mask).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            for i in range(1, n):
                v = lab == i
                if not 90 <= st[i, 4] <= .1*m.size or (v & rim).sum() < 3:
                    continue
                xy, side = _square(obs, v, fan, {})
                colour = np.median(obs.camera.rgb[v].astype(float), axis=0)
                spread = float(np.median(np.abs(obs.camera.rgb[v].astype(float)-colour)))
                match = patch.agreement(colour, name)
                area = float(cv2.contourArea(cv2.convexHull(pts[v][:, :2].astype(np.float32))))
                q = pts[v]-pts[v].mean(0)
                normal = np.linalg.svd(q, full_matrices=False)[2][2]
                bent, tilt = float(np.quantile(np.abs(q @ normal), .95)), float(np.arccos(min(1., abs(normal[2]))))
                rows.append(dict(how=how, bent=bent, tilt=tilt, side=side, match=match, spread=spread, area=area, pixels=int(st[i, 4])))
                if not (.05 < side < .20 and .35*side**2 < area < 1.1*side**2 and spread < 12 and bent < .0025 and tilt < .27):
                    continue
                raised = how in ("height", "layer")
                score = 2*match+.8*raised-3*abs(np.log(side/.10))
                if (match > .12 or raised) and (best is None or score > best[0]):
                    best = (score, v, .002 if tilt > .03 else max(0., float(np.median(pts[v][:, 2])-obs.table_z)))   # a leaning mat falls flat
        log["parts"] = rows[:12]
        need(best is not None, "no mat, neither whole nor beside the fan")
        mask, rise = best[1:]
    xy, side = _square(obs, mask, fan, log)
    log.update(centre=xy.tolist(), side=side)
    need(.05 < side < .30, "mat size")
    return xy, max(0., rise)


def ahead(arms):
    """The robot's straight-ahead direction, square to the line between its resting hands."""
    d = arms["right"].xyz[:2]-arms["left"].xyz[:2]
    n = np.linalg.norm(d)
    need(n > .2, "hands too close to tell the robot's direction")
    return np.array([-d[1], d[0]])/n


def turn(a):
    return np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])


def wrap(a):
    return float((a+np.pi) % (2*np.pi)-np.pi)


def plan(obs, fan, goal, rise, toward, state, hands, log):
    """Hand, lean and turning direction for the whole job, all checked in the arm model before the first command."""
    p, ok = c.cloud(obs)
    use = ok & (p[..., 2] > obs.table_z+.006) & ~c.own_hands(obs, p)
    whole = cKDTree(p[use]) if use.any() else None
    f = np.r_[fan.front, 0.]
    g = np.array([-f[1], f[0], 0.])
    # Loose pixels of the grille belong to the fan too.
    r = p[..., :2]-fan.centre
    own = (np.abs(r @ f[:2]) < .075) & (np.abs(r @ g[:2]) < .075) & (p[..., 2] < obs.table_z+fan.height+.01) & (p[..., 2] > obs.table_z+.02)
    others = use & ~own & ~cv2.dilate(fan.mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    need(fan.width < .084, "motor too thick for the jaws")
    outline = c.body(.090)
    angle = wrap(np.arctan2(toward[1], toward[0])-fan.heading)
    offset = fan.grip[:2]-fan.centre
    # Height of the fan's foot while it travels: over everything between the two places.
    a, b = fan.centre, goal
    q = p[others]
    t = np.clip((q[:, :2]-a) @ (b-a)/max(1e-9, (b-a) @ (b-a)), 0, 1)
    lane = np.linalg.norm(q[:, :2]-a-t[:, None]*(b-a), axis=1) < .085
    over = float(max(.05, np.quantile(q[lane, 2], .995)-obs.table_z+.02)) if lane.any() else .05
    log.update(turn_deg=float(np.rad2deg(angle)), over=over, reasons={})

    def no(why):
        log["reasons"][why] = log["reasons"].get(why, 0)+1

    best = None
    for hand in hands:
        p0, R0 = state[hand]
        for lean in (0., .20, .40, -.20):
            x = -np.cos(lean)*UP+np.sin(lean)*f          # lean > 0: the wrist stands back from the disc
            for half in (1., -1.):
                R = c.axes(x, half*g)
                pre = fan.grip-.075*x
                P = np.stack([pre, fan.grip])
                if not _fits(p[use], fan.grip, R, outline):
                    no("no room at the motor")
                    continue
                for way in ((angle, angle-np.sign(angle or 1.)*2*np.pi) if abs(angle) > np.deg2rad(100) else (angle,)):
                    n = max(2, int(np.ceil(abs(way)/.45)), int(np.ceil(np.linalg.norm(goal-fan.centre)/.08)))
                    s = np.linspace(0, 1, n+1)
                    up = fan.grip+over*UP
                    X = [up]
                    Y = [R]
                    for u in s[1:]:
                        T = turn(way*u)
                        foot = fan.centre+(goal-fan.centre)*u
                        X.append(np.r_[foot+T[:2, :2] @ offset, up[2]])
                        Y.append(T @ R)
                    end = X[-1]+(rise+.004-over)*UP
                    X, Y = np.array(X+[end, end+.10*UP]), np.array(Y+[Y[-1], Y[-1]])
                    W, V = np.r_[P, X], np.r_[np.stack([R, R]), Y]
                    qs, good = c.solve(hand, W, V, obs.table_z)
                    if not good.any(1).all():
                        no("out of reach")
                        continue
                    way_q = c.path(qs, good, None, 1.6)
                    if way_q is None:
                        no("no continuous arm motion")
                        continue
                    other = obs.arms["left" if hand == "right" else "right"].xyz
                    if np.linalg.norm(W-other, axis=1).min() < .12:
                        no("other hand in the way")
                        continue
                    stops = approach(hand, p0, R0, pre, R, obs.table_z, whole, outline)
                    if stops is None:
                        no("no free way to the fan")
                        continue
                    cost = way_q[0]+.6*abs(way)+1.5*abs(lean)+.5*len(stops)
                    if best is None or cost < best["cost"]:
                        best = dict(cost=float(cost), hand=hand, R=R, pre=pre, stops=stops, X=X, Y=Y, way=float(way), lean=lean)
    need(best is not None, "no arm motion: "+(max(log["reasons"], key=log["reasons"].get) if log["reasons"] else "none"))
    log["choice"] = dict(hand=best["hand"], lean=best["lean"], way_deg=float(np.rad2deg(best["way"])), cost=best["cost"])
    return best


def _fits(q, x, R, outline):
    """The open hand around the motor touches no seen point outside the gap between its pads."""
    d = (q-x) @ R
    inside = (np.abs(d[:, 1]) < .044) & (d[:, 0] > -.030)
    rest = q[~inside]
    return c.clear(x[None], R[None], outline, cKDTree(rest) if len(rest) else None, .003) >= 0


def approach(hand, p0, R0, pre, R, table, tree, outline):
    """Straight, or by way of a higher point."""
    for via in ([], [np.r_[(p0[:2]+pre[:2])/2, max(p0[2], pre[2])+.03]], [np.r_[pre[:2], max(p0[2], pre[2])+.05]]):
        stops, a, Ra, bad = [], p0, R0, False
        for b in [*via, pre]:
            X, Y = c.line(a, Ra, b, R)
            if not c.solve(hand, X, Y, table)[1].any(1).all() or c.clear(X, Y, outline, tree, .008) < 0:
                bad = True
                break
            stops += list(zip(X, Y))
            a, Ra = b, R
        if not bad:
            return stops
    return None


def attempt(env, obs, move, d, look, memory):
    seen = d["seen"] = []
    found = find(obs, seen)
    if look and not found:                          # set down at the edge of the picture
        found = find(obs, seen, True)
    if look and memory.get("size"):
        found = [v for v in found if abs(v.height-memory["size"]) < .02]
    need(found, "no fan standing on the table")
    need(len(found) == 1, "several fans")
    fan = found[0]
    F = np.array([[fan.front[0], -fan.front[1]], [fan.front[1], fan.front[0]]])
    if look == 0:
        need(fan.grip is not None, "motor hidden")
        memory.update(size=fan.height, width=fan.width, centre=F.T @ (fan.centre-fan.disc), high=fan.grip[2],
                      grip=F.T @ (fan.grip[:2]-fan.disc))
    else:                                           # its hidden parts are where the first look saw them, relative to the disc
        fan.centre = fan.disc+F @ memory["centre"]
        fan.grip = np.r_[fan.disc+F @ memory["grip"], memory["high"]]
        fan.width = memory["width"]
    if "goal" not in memory:
        memory["toward"] = -ahead(obs.arms)
        d["mat"] = {}
        memory["goal"] = mat(obs, fan, d["mat"])
    goal, rise = memory["goal"]
    toward = memory["toward"]
    miss = float(np.linalg.norm(fan.centre-goal))
    off = wrap(np.arctan2(toward[1], toward[0])-fan.heading)
    d.update(front_deg=float(np.rad2deg(fan.heading)), centre=fan.centre.tolist(), miss=miss, off_deg=float(np.rad2deg(off)))
    if look and miss < XY_OK and abs(off) < YAW_OK:
        d["placed"] = True
        return True
    arm = c.named_arm(obs.instruction)
    state = {h: move.state(h)[:2] for h in c.HANDS}
    b = plan(obs, fan, goal, rise, toward, state, [arm] if arm and not look else list(c.HANDS), d)
    hand, R = b["hand"], b["R"]
    for i, (x, r) in enumerate(b["stops"]):
        last = i+1 == len(b["stops"])
        move.go(hand, x, r, 1., "approach", tolerance=.006 if last else .02, allow=.03)
    move.go(hand, fan.grip, R, 1., "lower", tolerance=.004, allow=.012)
    width = move.go(hand, fan.grip, R, 0., "grasp", dwell=3)
    if move.done:
        return True

    def let_go(why, x, r):
        move.go(hand, x, r, 1., "release", dwell=2, allow=.05)
        move.go(hand, x-.09*r[:, 0], r, 1., "retract", allow=.06)
        raise Missed(why)
    if not .45*fan.width < 2*c.OPEN*width < 1.35*fan.width+.006:
        let_go("the jaws did not close on the motor", fan.grip, R)
    d["grip_mm"] = 90*width
    X, Y = b["X"], b["Y"]
    for i, (x, r) in enumerate(zip(X[:-2], Y[:-2])):
        width = move.go(hand, x, r, 0., "transport" if i else "lift", tolerance=.010, allow=.03)
        if move.done:
            return True
        if width < .02:
            let_go("fan lost on the way", x, r)
    move.go(hand, X[-2], Y[-2], 0., "place", tolerance=.004, tries=4, allow=.02)
    if move.done:
        return True
    move.go(hand, X[-2], Y[-2], 1., "release", dwell=2, allow=.02)
    if move.done:
        return True
    move.go(hand, X[-1], Y[-1], 1., "retract", allow=.05)
    if move.done:
        return True
    home, Rh = memory["home"][hand]
    try:                                            # out of the picture before the next look
        move.go(hand, home, Rh, 1., "clear", tolerance=.02, tries=8, allow=9.)
    except PlanningError:
        pass
    return move.done


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"] = []
        memory = dict(home={h: move.state(h)[:2] for h in c.HANDS})
        frame = obs
        for look in range(LOOKS):
            if look:
                frame = env.observe()
            if save_frame:
                save_frame(look, frame)
            d = {}
            detail["looks"].append(d)
            try:
                if attempt(env, frame, move, d, look, memory):
                    return
            except Missed as e:
                d["missed"] = str(e)
        raise PlanningError(detail["looks"][-1].get("missed", "not confirmed"))
    import tools6
    return tools6.session(env, obs, "fan", run)
