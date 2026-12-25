"""Clear several standing bottles off the table into a bin that stands beside it.

One look per bottle. The hand on the bin's side takes what it can reach from the side of the bottle, carries it over the bin and lets go. A bottle
out of its reach is first set down upright near the middle by the other hand. Bottles are found in depth as round upright columns; the
model is asked by name only when there are more columns than bottles in the sentence. Motion layer of contact5. Never run in a simulator.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from time import perf_counter
import re

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import contact5 as c
import hinge6
from contact5 import need, UP

NOUN = r"(?:bottles?)"
BIN = r"\b(?:\w*bin|(?:trash|waste|garbage|rubbish) ?(?:can|holder|container|basket|bucket))\b"
VERB = r"\b(?:pick|put|place|move|grab|drop|throw|collect|ensure|transfer|toss|set|clear|fill|deposit|relocate|load|take|remove|make sure|sort|empty)\b"
OTHER = r"\b(?:not|never|without|pour|dump|upright|shake|left (?:arm|hand)|right (?:arm|hand)|out of|from the (?!table\b|desk\b))"
LOOKS = 14


def parse(text):
    """Names of the bottles, at least two, or None."""
    s = " ".join(re.findall(r"[a-z]+(?:-[a-z]+)*|,", re.sub(r"[<>]", "", text.lower())))
    if not re.search(BIN, s) or not re.search(VERB, s) or re.search(OTHER, s):
        return None
    names = []
    for part in re.split(r",|\bwith the bottles\b|\band (?=the |a )|\bthen\b|\brepeat for\b|\binto\b|\binside\b|\bin (?=the )|\bto (?=the )|\bfor (?=the )|\bcontains\b", s):
        # A phrase counts once: its bottle, not a second mention of the same one ('it').
        m = re.search(r"\b(?:the|a) ((?:[a-z-]+ ){0,6}?"+NOUN+r"\b(?: with [a-z -]+)?)", " "+part)
        if m and not re.search(BIN, m.group(1)):
            names.append(re.sub(r" and (?:move|put|place|drop|set|throw)\b.*", "", m.group(1).strip()))
    return names if len(names) >= 2 else None


def select(text):
    return parse(text) is not None


@dataclass
class Column:
    xy: np.ndarray
    r: float
    top: float                  # seen height above the table; the picture may cut the rest off
    mask: np.ndarray
    box: np.ndarray


def columns(obs, log):
    """Round upright things with the size of a bottle."""
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    # A flat backdrop behind the table joins what is cut off by the image border: keep to what stands in front of it.
    back = float(np.quantile(p[ok & (np.abs(z) < .006), 1], .995))
    live = ok & (z > .03) & (z < .30) & (p[..., 1] < back-.03) & ~c.own_hands(obs, p)
    joined = cv2.morphologyEx(live.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Transparent and striped bottles show the ground through their holes. Fill the holes with the nearest seen depth of the column, then
    # cut where the surface jumps to something behind it.
    d = np.where(live, obs.camera.depth, 9.).astype(np.float32)
    d = cv2.erode(d, np.ones((5, 5), np.uint8))
    for axis in (0, 1):
        jump = np.abs(np.diff(d, axis=axis)) > .035
        joined[np.pad(jump, ((0, 1), (0, 0)) if axis == 0 else ((0, 0), (0, 1)))] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(joined, connectivity=4)
    h, w = live.shape
    out = []
    for i in range(1, n):
        if st[i, 4] < 150:
            continue
        m = (lab == i) & live
        q, hq = p[m], z[m]
        rows = []
        for a in (.045, .065, .085, .105, .125):
            s = q[np.abs(hq-a) < .010]
            if len(s) >= 12:
                front = s[s[:, 1] < np.quantile(s[:, 1], .1)+.05]       # not the ground behind it
                rows.append([*np.quantile(front[:, 0], [.01, .99]), np.quantile(front[:, 1], .02)])
        top = float(np.quantile(hq, .985))
        row = dict(pixels=int(m.sum()), top=round(top, 3), rows=len(rows))
        log.append(row)
        if len(rows) < 4 or top < .15:
            row["no"] = "not a tall column"
            continue
        rows = np.array(rows)
        wide = rows[:, 1]-rows[:, 0]
        row["wide"] = np.round(wide, 3).tolist()
        middle = (rows[:, 0]+rows[:, 1])/2
        agree = np.abs(middle-np.median(middle)) < .010          # one row may be joined with something behind
        # Cut off by the side of the picture: the width then says nothing, the visible arc still does.
        cut = st[i, 0] <= 1 or st[i, 0]+st[i, 2] >= w-1
        row["cut"] = bool(cut)
        if cut:
            if not .015 < wide.max() < .082:
                row["no"] = "width"
                continue
        elif not .042 < np.median(wide) < .082 or agree.sum() < 4:
            row["no"] = "width"
            continue
        else:
            rows, wide = rows[agree], wide[agree]
        # Round or flat? Fit a circle to the lower part, seen from one side.
        s = q[(hq > .04) & (hq < .13)]
        cx, r0 = float(np.median((rows[:, 0]+rows[:, 1])/2)), float(np.median(wide)/2)
        cy = float(np.median(rows[:, 2]))+r0
        if cut:                             # a common bottle whose visible edge is the seen one
            r0 = .031
            left = st[i, 0] <= 1
            cx = float(np.median(rows[:, 1])-r0 if left else np.median(rows[:, 0])+r0)
            cy = float(np.median(rows[:, 2]))+r0
        s = s[s[:, 1] < cy+.01]
        f = lambda v: np.r_[np.hypot(s[:, 0]-v[0], s[:, 1]-v[1])-v[2], (v[2]-r0)*20]
        v = least_squares(f, [cx, cy, r0], loss="soft_l1", f_scale=.004).x
        fit = float(np.median(np.abs(np.hypot(s[:, 0]-v[0], s[:, 1]-v[1])-v[2])))
        level = float(np.median(np.abs(s[:, 1]-np.median(s[:, 1]))))
        row.update(xy=np.round(v[:2], 3).tolist(), r=round(float(v[2]), 4), fit_mm=round(1000*fit, 2), flat_mm=round(1000*level, 2))
        if fit > .005 or level < 1.2*fit or level < .0025 or not .021 < v[2] < .042:
            row["no"] = "not round"
            continue
        out.append(Column(v[:2], float(v[2]), top, m, np.array([st[i, 0]/w, st[i, 1]/h, (st[i, 0]+st[i, 2])/w, (st[i, 1]+st[i, 3])/h])*1000))
    return out


def beside(obs, log):
    """The open bin beside the table: side, table edge, rim height, seen span along the edge."""
    p, ok = c.cloud(obs)
    flat = p[ok & (np.abs(p[..., 2]-obs.table_z) < .005)]
    for side in (-1., 1.):
        ends = [np.quantile(side*q[:, 0], .99) for y in np.arange(-.15, .30, .05) for q in [flat[np.abs(flat[:, 1]-y) < .025]] if len(q) > 60]
        if len(ends) < 4:
            continue
        edge = float(np.median(ends))
        m = ok & (side*p[..., 0] > edge+.012) & (p[..., 1] < np.quantile(flat[:, 1], .99)-.02) & (p[..., 2] < obs.table_z+.06) & (p[..., 2] > obs.table_z-.60)
        m &= ~c.own_hands(obs, p)
        q = p[m]
        row = dict(side=side, edge=round(edge, 3), pixels=len(q))
        log.append(row)
        if len(q) < 400:
            continue
        lo, hi = np.quantile(q[:, 1], [.03, .97])
        row.update(span=[round(float(lo), 3), round(float(hi), 3)], rim=round(float(np.quantile(q[:, 2], .98)), 3))
        if hi-lo < .20:
            row["no"] = "too short"
            continue
        return side, edge, float(np.quantile(q[:, 2], .98)), float(lo), float(hi)
    raise c.PlanningError("no bin beside the table")


def grips(obs, b, hand, rest, heights=(.095, .075, .115, .06)):
    """Pinch around the bottle from the side or from obliquely above."""
    tz = obs.table_z
    gap = min(.088, 2*b.r+.020)
    outline = c.body(gap)
    base = c.robot().hands[hand].centre[:2]
    az0 = np.arctan2(*(b.xy-base)[::-1])
    todo = []
    for h in heights:
        for pitch in (.35, .7, 0., 1.0):
            for swing in np.deg2rad([0., 25., -25., 50., -50.]):
                a = np.r_[np.cos(pitch)*np.array([np.cos(az0+swing), np.sin(az0+swing)]), -np.sin(pitch)]
                jaw = np.array([-np.sin(az0+swing), np.cos(az0+swing), 0.])
                P = np.r_[b.xy, tz+h]
                for sign in (1., -1.):
                    R = c.axes(a, sign*jaw)
                    pre = P-.10*a
                    if (outline @ R.T+P)[:, 2].min() < tz+.006 or (outline @ R.T+pre)[:, 2].min() < tz+.006:
                        continue
                    if c.clear(np.stack([pre, P]), np.stack([R, R]), outline, rest, .006) < 0:
                        continue
                    todo.append(dict(P=P, R=R, pre=pre, gap=gap, pitch=pitch, cost=.2*abs(swing)+.3*abs(pitch-.35)+4*abs(h-.095)))
    if not todo:
        return []
    X = np.concatenate([[o["pre"], o["P"], o["P"]+.05*UP] for o in todo])
    q, good = c.solve(hand, X, np.repeat(np.stack([o["R"] for o in todo]), 3, 0), tz)
    out = []
    for i, o in enumerate(todo):
        r = c.path(q[3*i:3*i+3], good[3*i:3*i+3])
        if r is not None:
            out.append(dict(o, cost=o["cost"]+r[0], hand=hand))
    return sorted(out, key=lambda o: o["cost"])


def solid(b, height=.225):
    """Outline points of the upright bottle about its foot. The hidden top is taken as tall as a common bottle."""
    a = np.arange(8)*np.pi/4
    return np.concatenate([np.c_[b.r*np.cos(a), b.r*np.sin(a), np.full(8, z)] for z in np.linspace(.01, max(b.top, height), 6)])


def route(hand, way, tz, rest, shape, outline, foot, floor):
    """Poses for a list of (place, attitude) corners if hand and carried bottle stay free, else None."""
    X, Y = [way[0][0]], [way[0][1]]
    for (a, Ra), (b, Rb) in zip(way, way[1:]):
        x, y = c.line(a, Ra, b, Rb)
        X, Y = X+list(x), Y+list(y)
    X, Y = np.array(X), np.array(Y)
    if rest is not None:
        if c.clear(X[1:], Y[1:], outline, rest, .010) < 0:
            return None
        if shape is not None and rest.query((X[1:, None]-[0, 0, foot]+shape).reshape(-1, 3))[0].min() < .012:
            return None
    q, good = c.solve(hand, X, Y, tz)
    r = c.path(q, good)
    return None if r is None else (r[0], X, Y)


def turned(R, turn):
    return Rotation.from_rotvec(UP*turn).as_matrix() @ R


def way_to(hand, start, o, tz, whole):
    outline = c.body(o["gap"])
    P, R, pre = o["P"], o["R"], o["pre"]
    front = np.r_[(start[0][:2]+pre[:2])/2, tz+.20]
    for via in ([], [(pre+[0, -.06, .06], R)], [(np.r_[pre[0], -.12, max(pre[2], tz+.12)], R)], [(front, R), (np.r_[pre[0], -.10, max(pre[2], tz+.12)], R)]):
        r = route(hand, [start]+via+[(pre, R)], tz, whole, None, outline, 0, 0)
        if r is not None:
            return r
    return None


def to_bin(obs, b, o, spot, rest, count=0):
    """Up, over the free front of the table, across the edge, let go over the bin."""
    side, edge, rim, lo, hi = spot
    tz, hand, P, R = obs.table_z, o["hand"], o["P"], o["R"]
    foot = P[2]-tz
    z = max(tz, rim)+.030+foot
    shape, outline = solid(b), c.body(o["gap"])
    up = np.r_[P[:2], max(z, P[2]+.05)]
    for out in (.15, .12, .18):                          # half a bottle length and more behind the edge
        # Another place for every bottle, so that they do not land on each other.
        for y in np.roll([(lo+hi)/2, (lo+hi)/2-.06, (lo+hi)/2+.06], -count):
            end = np.r_[side*(edge+out), y, up[2]]
            for turn in (0., .5*side*-1, .5*side, 1.*side*-1, 1.*side, 1.5*side, -1.5*side):
                Rt = turned(R, turn)
                if not c.solve(hand, end[None], Rt[None], tz)[1].any():
                    continue
                for via in ([], [(np.r_[P[0], -.10, up[2]], R)], [(np.r_[P[0], -.10, up[2]], R), (np.r_[side*(edge-.05), -.10, up[2]], Rt)], [(np.r_[side*(edge-.05), P[1]-.06, up[2]], Rt)]):
                    r = route(hand, [(P, R), (up, R)]+via+[(end, Rt)], tz, rest, shape, outline, foot, None)
                    if r is not None:
                        return dict(cost=r[0], X=r[1], Y=r[2], kind="bin")
    return None


def to_middle(obs, b, o, spot, rest, taker):
    """Set the bottle down where the other hand can take it to the bin."""
    side, tz, hand, P, R = spot[0], obs.table_z, o["hand"], o["P"], o["R"]
    foot = P[2]-tz
    shape, outline = solid(b), c.body(o["gap"])
    for x in np.array([.12, .08, .16, .04])*side:
        for y in (-.06, -.12, 0., -.17):
            s = np.array([x, y])
            if rest is not None and np.linalg.norm(rest.data[:, :2]-s, axis=1).min() < b.r+.035:
                continue
            e = replace(b, xy=s)
            later = grips(obs, e, taker, rest, heights=(.095, .075))
            if not any(to_bin(obs, e, g, spot, rest) for g in later[:3]):
                continue
            for up in (.05, .09):
                a = P+up*UP
                end = np.r_[s, P[2]+.003]
                for turn in (0., -.5*side, .5*side, side, -side):
                    Rt = turned(R, turn)
                    for via in ([], [(np.r_[P[0], -.08, a[2]], R)]):
                        r = route(hand, [(P, R), (a, R)]+via+[(end+up*UP, Rt), (end, Rt), ], tz, rest, shape, outline, foot, None)
                        if r is None:
                            continue
                        back = end-.10*Rt[:, 0]
                        if c.solve(hand, back[None], Rt[None], tz)[1].any():
                            return dict(cost=r[0], X=r[1], Y=r[2], kind="middle", back=back, xy=s)
    return None


def choose(obs, move, todo, spot, d, until, count):
    p, ok = c.cloud(obs)
    use = ok & (p[..., 2] > obs.table_z+.008) & ~c.own_hands(obs, p)
    whole = cKDTree(p[use])
    near = c.HANDS[0] if spot[0] < 0 else c.HANDS[1]
    far = c.HANDS[1-c.HANDS.index(near)]
    state = {h: move.state(h)[:2] for h in c.HANDS}
    fails = d["fails"] = {}

    def no(w):
        fails[w] = fails.get(w, 0)+1
    # Nearest to the bin first: it frees the way for the others.
    order = sorted(todo, key=lambda b: -spot[0]*b.xy[0]+.3*b.xy[1])
    for kind, hand in (("bin", near), ("middle", far)):
        for b in order:
            grown = np.linalg.norm(p[..., :2]-b.xy, axis=2) < b.r+.018
            rest = p[use & ~grown & ~b.mask]
            rest = cKDTree(rest) if len(rest) else None
            g = grips(obs, b, hand, rest)
            if not g:
                no(hand+": no grip")
            for o in g[:14]:
                if perf_counter() > until:
                    raise c.PlanningError("no time left for planning")
                w = way_to(hand, state[hand], o, obs.table_z, whole)
                if w is None:
                    no(hand+": way to the bottle")
                    continue
                t = to_bin(obs, b, o, spot, rest, count) if kind == "bin" else to_middle(obs, b, o, spot, rest, near)
                if t is None:
                    no(hand+": carry to "+kind)
                    continue
                return b, o, w, t
    raise c.PlanningError("no bottle can be moved: "+(max(fails, key=fails.get) if fails else "none seen"))


def home(move, hand, rest_pose, tz, whole):
    """Back to where the hand started. The way over the table is free when the arm model and the scene say so, else straight up first."""
    x, r, _ = move.state(hand)
    goal, R = rest_pose
    for via in ([], [(np.r_[x[:2], max(x[2], tz+.20)], r)], [(np.r_[(x[:2]+goal[:2])/2, max(x[2], tz+.2)], r)]):
        w = route(hand, [(x, r)]+via+[(goal, R)], tz, whole, None, c.body(.09), 0, 0)
        if w is not None:
            for a, b in zip(w[1][1:], w[2][1:]):
                move.go(hand, a, b, 1., "home", tolerance=.03, allow=.08)
            return
    move.go(hand, goal, R, 1., "home", tolerance=.03, allow=.30)


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        names = parse(obs.instruction)
        detail.update(names=names, looks=[], bin=[])
        rest_pose = {h: move.state(h)[:2] for h in c.HANDS}
        spot = beside(obs, detail["bin"])
        frame, targets, done, missed, first = obs, None, 0, 0, perf_counter()
        for look in range(LOOKS):
            if look:
                frame = env.observe()
            if save_frame and look < 12:
                save_frame(look, frame)
            d = dict(seen=[])
            detail["looks"].append(d)
            seen = columns(frame, d["seen"])
            if targets is None:
                need(seen, "no standing bottle")
                if len(seen) > len(names):
                    # More round columns than bottles asked for: one question per name.
                    from drawer import overlap
                    left, picked = list(seen), []
                    for name in names[:2]:             # the receipt rule allows two model calls
                        if not left:
                            break
                        box = c.ask(planner, frame, "grab the "+name, plans, move.tracked, env)
                        left.sort(key=lambda b: -overlap(b.mask, box))
                        if box is not None and overlap(left[0].mask, box) > .4:
                            picked.append(left.pop(0))
                    # Bottles nobody pointed at fill the list, the best rounds first.
                    picked += sorted(left, key=lambda b: abs(b.r-.032))[:len(names)-len(picked)]
                    seen = picked
                targets = [b.xy for b in seen]
                detail["targets"] = [t.round(3).tolist() for t in targets]
                detail["short"] = len(names)-len(targets)
            todo = [min((b for b in seen if np.linalg.norm(b.xy-t) < .05), key=lambda b: np.linalg.norm(b.xy-t), default=None) for t in targets]
            for i, b in enumerate(todo):
                if b is not None:
                    targets[i] = b.xy
            # One can stand behind another: the sentence says how many there are, so a later look may complete the list.
            for b in seen:
                if done+len(targets) < len(names) and not any(np.linalg.norm(b.xy-t) < .06 for t in targets):
                    targets.append(b.xy)
                    todo.append(b)
            left = [b for b in todo if b is not None]
            if not left:
                need(done, "bottles no longer seen")
                break
            b, o, w, t = choose(frame, move, left, spot, d, perf_counter()+(4. if not env.steps else 30.), done)
            i = next(k for k, v in enumerate(todo) if v is b)
            hand, wide = o["hand"], c.command(o["gap"])
            d["choice"] = dict(kind=t["kind"], hand=hand, xy=b.xy.round(3).tolist(), pitch=o["pitch"], grip_z=float(o["P"][2]-frame.table_z), end=t["X"][-1].round(3).tolist())
            for k, (x, r) in enumerate(zip(w[1][1:], w[2][1:])):
                move.go(hand, x, r, wide, "approach", tolerance=.02 if k+2 < len(w[1]) else .006, allow=.03)
            move.go(hand, o["P"], o["R"], wide, "around", tolerance=.004, allow=.012)
            width = move.go(hand, o["P"], o["R"], 0., "grasp", dwell=3)
            p, ok = c.cloud(frame)
            far = ok & (p[..., 2] > frame.table_z+.008) & ~c.own_hands(frame, p) & (np.linalg.norm(p[..., :2]-b.xy, axis=2) > b.r+.018)
            scene = cKDTree(p[far]) if far.any() else None
            if move.done:
                return
            if width < .25:                             # a bottle holds the pads several centimetres apart
                move.go(hand, o["P"], o["R"], wide, "release", dwell=2)
                move.go(hand, o["pre"], o["R"], wide, "retract", allow=.05)
                missed += 1
                need(missed < 3, "bottle not held")
                home(move, hand, rest_pose[hand], frame.table_z, scene)
                continue
            for x, r in zip(t["X"][1:], t["Y"][1:]):
                now = move.go(hand, x, r, 0., "carry", tolerance=.010, allow=.03)
                if move.done:
                    return
                need(now > .25, "bottle lost on the way")
            move.go(hand, t["X"][-1], t["Y"][-1], 1., "release", dwell=3)
            if move.done:
                return
            if t["kind"] == "middle":
                move.go(hand, t["back"], t["Y"][-1], 1., "retract", allow=.05)
                targets[i] = t["xy"]
            else:
                targets.pop(i)
                done += 1
            detail["stored"] = done
            home(move, hand, rest_pose[hand], frame.table_z, scene)
            if not targets and done < len(names):
                again = columns(env.observe(), [])      # is one left that was hidden?
                if again:
                    continue
            if not targets:
                for _ in range(10):             # the last one is still falling
                    if not move.done:
                        move.go(hand, *move.state(hand)[:2], 1., "wait", allow=np.inf)
                break
        need(not targets, "bottles left on the table")
        need(done >= len(names), "fewer bottles found than named")
    return c.session(env, obs, obs.instruction, "bottles", run)
