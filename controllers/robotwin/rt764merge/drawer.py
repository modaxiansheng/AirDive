"""Open a drawer and put an object into it. Two hands: one takes the object, the other pulls the drawer and keeps holding it.

Front, handle bars and object come from depth. The model is asked for one thing only: where the named object is.
A drawer is taken when the whole motion of both hands passes in the arm model. Bars are tried from the lowest up, because a hand that
comes from above must fit over the open drawer. Motion layer, attitudes and record are those of contact5.
Never run in a simulator.
"""
from __future__ import annotations
from time import perf_counter
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import contact5 as c
import hinge6
from contact5 import need, UP
from pour import way_in

PULL = .16              # opened length: longest graspable object plus a hand; four steps
STEP = .04
TIP, FREE = hinge6.TIP, hinge6.FREE
GAP = .040              # opening around the bar
WIDE = .080             # widest thing taken between the pads (they open to 0.09 m)
OPENS = r"\b(?:open|opens|opened|opening|pull|pulls|pulling|slide|slides|sliding|access|unlock)\b"
PUTS = r"\b(?:put|puts|putting|place|places|placing|set|sets|setting|drop|store|stow|insert|lay|move|moves|transfer|stick)\b"
OTHER = r"\b(?:close|closes|closing|shut|not|never|without|remove|out of|take from|left (?:arm|hand)|right (?:arm|hand)|both)\b"
# Everyday sizes in metres. They only separate things when the model box lies on none of them.
KIND = {"stapler": (.03, .11, .04), "mouse": (.055, .09, .035), "phone": (.07, .14, .012), "car": (.05, .10, .045), "toycar": (.05, .10, .045),
        "rubikscube": (.057, .057, .057), "cube": (.057, .057, .057), "bread": (.06, .08, .05), "cards": (.065, .09, .02), "playingcards": (.065, .09, .02),
        "card": (.065, .09, .02), "tea": (.06, .10, .07), "coffee": (.06, .08, .08), "soap": (.05, .08, .03), "box": (.06, .09, .06)}


def parse(text):
    """The thing to be stored, in the words of the sentence. None when this is not 'open a drawer and put something in it'."""
    s = " ".join(re.findall(r"[a-z]+(?:[-'][a-z]+)*", re.sub(r"[<>]", "", text.lower())))
    if not re.search(r"\bdrawers?\b", s) or not re.search(OPENS, s) or re.search(OTHER, s):
        return None
    for m in re.finditer(PUTS+r" (?:the |a |an )?(.+?) (?:inside|into|in)\b", s):
        thing = m.group(1)
        if not re.search(r"\b(?:drawer|cabinet|it|them)\b", thing) and len(thing.split()) < 12:
            return thing
    return None


def select(text):
    return parse(text) is not None


# -- what is seen -------------------------------------------------------------------------------------------------------------
def fronts(obs, log):
    """Upright faces with level bars: [(normal, offset, [bars from low to high])], a bar is (middle, half length, front relief)."""
    xyz, ok = hinge6.points(obs.camera)
    out = []
    found, live = hinge6.faces(xyz, ok, obs.table_z, log)
    for n, off, row in found:
        t = np.array([n[1], -n[0], 0.])
        relief = off-xyz @ n
        # The bars float in front of the face, so everything of that depth joined in the image is one of them.
        region = live & (relief > .007) & (relief < .06)
        k, lab, st, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
        bars = []
        for i in range(1, k):
            if st[i, 4] < 40 or st[i, 2] < 3*st[i, 3]:
                continue
            q = xyz[lab == i]
            a, b = np.quantile(q @ t, [.01, .99])
            low, high = np.quantile(q[:, 2], [.02, .98])
            front = float(np.quantile(relief[lab == i], .9))
            if b-a < .08 or high-low > .020 or front < TIP+.004:
                continue
            # Face behind the bar, above and below it.
            on = (np.abs(relief) < .006) & live
            band = on & (xyz @ t > a) & (xyz @ t < b)
            up, down = ((band & (d > .008) & (d < .05)).sum() for d in (xyz[..., 2]-high, low-xyz[..., 2]))
            if min(up, down) < 60:
                continue
            bars.append((n*(off-front)+t*(a+b)/2+UP*(low+high)/2, (b-a)/2, front))
        if bars:
            bars.sort(key=lambda v: v[0][2])
            row["bars"] = [[*np.round(v[0], 4).tolist(), round(v[1], 3), round(v[2], 4)] for v in bars]
            out.append((n, off, bars))
    return out


class Thing:
    def __init__(s, q, box, mask):
        s.points, s.box, s.mask = q, box, mask
        s.top, s.base = float(np.quantile(q[:, 2], .985)), 0.
        cap = q[q[:, 2] > s.top-.012, :2].astype(np.float32)
        rect = cv2.minAreaRect(cap if len(cap) > 20 else q[:, :2].astype(np.float32))
        s.xy = np.array(rect[0], float)
        e = cv2.boxPoints(rect).astype(float)
        a, b = e[1]-e[0], e[2]-e[1]
        if np.linalg.norm(a) > np.linalg.norm(b):
            a, b = b, a
        s.size = (float(np.linalg.norm(a)), float(np.linalg.norm(b)))
        s.narrow = a/max(1e-6, s.size[0])
        s.long = np.array([-s.narrow[1], s.narrow[0]])


def things(obs, front, log):
    """Loose objects on the table that fit between the pads."""
    p, ok = c.cloud(obs)
    z = p[..., 2]-obs.table_z
    live = ok & (z > .006) & (z < .26) & ~c.own_hands(obs, p)
    n, off, _ = front
    live &= off-p @ n > .045                                # nothing of the cabinet, nothing behind its front
    k, lab, st, _ = cv2.connectedComponentsWithStats(live.astype(np.uint8))
    h, w = live.shape
    out = []
    for i in range(1, k):
        if st[i, 4] < 100:
            continue
        m = lab == i
        x, y, dx, dy, _ = st[i]
        t = Thing(p[m], np.array([x/w, y/h, (x+dx)/w, (y+dy)/h])*1000, m)
        row = dict(at=t.xy.round(3).tolist(), size=[round(v, 3) for v in t.size], height=round(t.top-obs.table_z, 3), pixels=int(st[i, 4]))
        log.append(row)
        if t.size[0] > WIDE or t.top-obs.table_z < .010 or t.size[1] > .20:
            row["no"] = "does not fit between the pads"
            continue
        out.append((t, row))
    return out


def overlap(mask, box):
    """Share of the object inside the model box, and of the box inside the object's outline. Both must be large for a real match."""
    if box is None:
        return 0.
    h, w = mask.shape
    y, x = np.nonzero(mask)
    x, y = x*1000/w, y*1000/h
    a = float(np.mean((x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])))
    u = np.array([max(box[0], x.min()), max(box[1], y.min()), min(box[2], x.max()), min(box[3], y.max())])
    b = max(0., u[2]-u[0])*max(0., u[3]-u[1])/max(1., (box[2]-box[0])*(box[3]-box[1]))
    return min(a, 1.)*.5+b*.5


def rank(found, box, thing, table_z):
    kind = next((KIND[w] for w in reversed(re.split(r"[\s-]+", thing)) if w in KIND), None)
    rows = []
    for t, row in found:
        v = 2.5*overlap(t.mask, box)
        if kind is not None:
            v -= float(np.abs(np.log(np.array([*t.size, t.top-table_z])/kind)) @ [.6, .6, .4])
        row["score"] = round(v, 3)
        rows.append((v, t))
    return [t for _, t in sorted(rows, key=lambda r: -r[0])], kind is not None


# -- how to move --------------------------------------------------------------------------------------------------------------
def bar_plan(obs, front, bar, hand, start, whole, side):
    """Grip on the bar, straight pull. All poses in one joint configuration."""
    n, off, _ = front
    mid, half, relief = bar
    t = np.array([n[1], -n[0], 0.])
    outline = c.body(GAP)
    into = max(0., min(.003, relief-TIP-FREE))
    pinch = mid+into*n
    best = None
    for shift in (0., .3*half, -.3*half, .6*half, -.6*half):
        P = pinch+shift*t
        for pitch in (0., .25, .5, .8):
            for swing in np.deg2rad([0., 20., -20., 40., -40.]):
                a = np.cos(pitch)*(np.cos(swing)*n+np.sin(swing)*t)-np.sin(pitch)*UP
                for sign in (1., -1.):
                    R = c.axes(a, sign*UP)
                    body = outline @ R.T
                    if ((body+P) @ n > off-.002).any() or (body+P)[:, 2].min() < obs.table_z+.006:
                        continue
                    pre = P-.07*a
                    X = np.stack([pre]+[P-n*STEP*i for i in range(int(round(PULL/STEP))+1)])
                    if (body+X[-1])[:, 2].min() < obs.table_z+.006:
                        continue
                    q, good = c.solve(hand, X, np.repeat(R[None], len(X), 0), obs.table_z)
                    r = c.path(q, good)
                    if r is None:
                        continue
                    v = r[0]+.5*abs(shift)/half+.3*pitch+.2*abs(swing)-.3*side*np.sign(shift)*(shift != 0)
                    if best is not None and v >= best["value"]:
                        continue
                    stops = way_in(obs, dict(pre=pre, R=R), hand, start, whole)
                    way = c.solve(hand, *map(np.stack, zip(*stops)), obs.table_z) if stops else None
                    way = c.path(*way) and way[0][np.arange(len(stops)), c.path(*way)[1]] if stops else None
                    if way is not None:
                        best = dict(value=float(v), P=P, R=R, X=X[1:], q=q[1:][np.arange(len(X)-1), r[1][1:]], stops=stops, way=way, pitch=pitch, swing=float(swing), shift=float(shift), hand=hand)
        if best is not None and shift:
            break
    return best


def lift_options(obs, t, hand, start, trees):
    """Top or inclined pinch across a side that fits. The object stays level later."""
    whole, rest = trees
    tz, h = obs.table_z, t.top-obs.table_z
    z = tz+max(.011, h-min(.037, .52*h))
    out = []
    for j, (jaw, wide, long) in enumerate(((t.narrow, t.size[0], t.long), (t.long, t.size[1], t.narrow))):
        if wide > WIDE:
            continue
        gap = min(.088, wide+.022)
        outline = c.body(gap)
        jaw, ahead = np.r_[jaw, 0.], np.r_[long, 0.]
        for lean in (0., .3, -.3, .6, -.6):
            x = -np.cos(lean)*UP+np.sin(lean)*ahead
            for sign in (1., -1.):
                R = c.axes(x, sign*jaw)
                P = np.r_[t.xy, z]
                if (outline @ R.T+P)[:, 2].min() < tz+.001:
                    continue
                pre = P-.08*x
                X = np.stack([pre, P, P+[0, 0, .06]])
                Y = np.repeat(R[None], 3, 0)
                if c.clear(X, Y, outline, rest, .006) < 0:
                    continue
                q, good = c.solve(hand, X, Y, tz)
                r = c.path(q, good)
                if r is not None:
                    out.append(dict(value=r[0]+.4*abs(lean)+.3*j, P=P, R=R, pre=pre, gap=gap, lean=lean, jaw=jaw, wide=wide, across=long, hand=hand))
    return sorted(out, key=lambda o: o["value"])


def hulls(hand, q):
    """Spheres of one arm for joint solutions: centres (N,B,3) and radii."""
    h = c.robot().hands[hand]
    m = h.ball_i >= 1
    return h.balls(*h.frames(np.atleast_2d(q)))[:, m], h.ball_r[m]


def apart(a, b):
    """Smallest gap between two arms over all pairs of poses."""
    (x, r), (y, s) = a, b
    d = np.linalg.norm(x[:, None, :, None]-y[None, :, None], axis=-1)-r[:, None]-s
    return float(d.min())


def store_plan(obs, t, o, goal, front, bar, puller, face_tree):
    """Lift, carry level, stand over the drawer, release with the pads just above its rim. The other hand is still at the bar."""
    n, off, _ = front
    tz, hand = obs.table_z, o["hand"]
    rim = bar[0][2]+.018                                    # the front board ends a little above its bar
    below = o["P"][2]-tz                                   # pinch point above the object's base
    drop = rim+TIP+.006
    high = max(drop, rim+below+.018)
    hold = hulls(puller["hand"], puller["q"][-1])
    wide = np.array([n[1], -n[0], 0.])
    outline = c.body(.09)
    best = None
    base = np.arctan2(*wide[:2][::-1])-np.arctan2(*(o["across"][::-1]))      # long side of the object along the drawer front
    turns = [base, base+np.pi]+([base+np.pi/2, base-np.pi/2] if t.size[1] < .095 else [])
    for turn in turns:
        turn = (turn+np.pi) % (2*np.pi)-np.pi
        K = Rotation.from_rotvec(UP*turn).as_matrix()
        R1 = K @ o["R"]
        over, down = np.r_[goal, high], np.r_[goal, drop]
        for lift in (max(high-o["P"][2], .10), max(high-o["P"][2], .10)+.03):
            up = o["P"]+[0, 0, lift]
            way = [(o["P"], o["R"]), (up, o["R"]), (np.r_[goal, max(up[2], high)], R1), (down, R1)]
            X, Y, leg = [way[0][0]], [way[0][1]], [0]
            for i, ((a, Ra), (b, Rb)) in enumerate(zip(way, way[1:])):
                x, y = c.line(a, Ra, b, Rb)
                X, Y, leg = X+list(x), Y+list(y), leg+[i+1]*len(x)
            X, Y = np.array(X), np.array(Y)
            q, good = c.solve(hand, X, Y, tz)
            r = c.path(q, good)
            if r is None:
                continue
            # The hand must keep clear of the bars above the drawer and of the other arm.
            if ((outline @ R1.T+down) @ n).max() > off-bar[2]-.006 or c.clear(X[2:], Y[2:], outline, face_tree, .006) < 0:
                continue
            use = q[np.arange(len(X)), r[1]]
            gap = apart(hulls(hand, use), hold)
            if gap < .012:
                continue
            v = r[0]+o["value"]+.1*abs(turn)
            if best is None or v < best["value"]:
                best = dict(value=float(v), X=X, Y=Y, leg=leg, q=use, gap=gap, turn=float(turn))
    return best


def plan(obs, move, found, fronts_, d, until):
    p, ok = c.cloud(obs)
    use = ok & (p[..., 2] > obs.table_z+.006) & ~c.own_hands(obs, p)
    whole = cKDTree(p[use])
    state = {h: move.state(h)[:2] for h in c.HANDS}
    fails = d["fails"] = {}

    def no(why):
        fails[why] = fails.get(why, 0)+1
    for t in found:
        rest = cKDTree(p[use & ~cv2.dilate(t.mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)])
        for hand in sorted(c.HANDS, key=lambda h: np.linalg.norm(state[h][0][:2]-t.xy)):
            other = c.HANDS[1-c.HANDS.index(hand)]
            grips = lift_options(obs, t, hand, state[hand], (whole, rest))
            if not grips:
                no(hand+": no grip on the object")
                continue
            for front in fronts_:
                n, off, bars = front
                face = np.abs(off-p @ n-.02) < .045
                tree = cKDTree(p[use & face])
                for bar in bars:
                    if perf_counter() > until:
                        need(False, "no time left for planning")
                    pull = bar_plan(obs, front, bar, other, state[other], whole, 1. if other == "right" else -1.)
                    if pull is None:
                        no(other+": bar out of reach")
                        continue
                    goal = middle(front, bar, PULL)
                    for o in grips[:12]:
                        o["stops"] = way_in(obs, o, hand, state[hand], whole)
                        if o["stops"] is None:
                            no(hand+": way to the object")
                            continue
                        s = store_plan(obs, t, o, goal, front, bar, pull, tree)
                        if s is None:
                            no(hand+": way into the drawer")
                            continue
                        held = hulls(hand, s["q"][[i for i, k in enumerate(s["leg"]) if k <= 1][-1]])
                        if min(apart(held, hulls(other, pull["q"])), apart(held, hulls(other, pull["way"]))) < .012:
                            no("arms too close while pulling")
                            continue
                        return dict(thing=t, grip=o, pull=pull, store=s, front=front, bar=bar)
    raise c.PlanningError("no complete motion: "+(max(fails, key=fails.get) if fails else "nothing seen"))


def middle(front, bar, pulled):
    """Middle of the open length: between the inside of the front board and the bars above."""
    n, off, _ = front
    mid, _, relief = bar
    near, far = off+.013-pulled, off-relief
    return (mid+((near+far)/2-mid @ n)*n)[:2]


# -- run ----------------------------------------------------------------------------------------------------------------------
class Missed(c.PlanningError):
    pass


def attempt(env, obs, move, d, plans, planner, look):
    thing = parse(obs.instruction)
    d.update(named=thing, faces=[], things=[])
    seen = fronts(obs, d["faces"])
    need(seen, "no drawer front with a level bar")
    seen.sort(key=lambda f: -len(f[2]))
    found = things(obs, seen[0], d["things"])
    need(found, "no loose object that fits between the pads")
    # One object is asked for in the words of the sentence. In version 1 the whole sentence was asked and the cabinet came back twice.
    box = c.ask(planner, obs, "grab the "+thing, plans, move.tracked, env)
    order, known = rank(found, box, thing, obs.table_z)
    need(overlap(order[0].mask, box) > .3 or known, "the model box holds no loose object")
    d["box"] = box
    t0 = perf_counter()
    best = plan(obs, move, order[:1], seen, d, t0+(3. if not env.steps else 8.))
    o, pull, s, hand, other = best["grip"], best["pull"], best["store"], best["grip"]["hand"], best["pull"]["hand"]
    d["choice"] = dict(object=best["thing"].xy.tolist(), hand=hand, lean=o["lean"], jaw_m=o["wide"], bar=best["bar"][0].tolist(), pitch=pull["pitch"], swing=pull["swing"],
                       shift=pull["shift"], arms_gap=s["gap"], plan_ms=(perf_counter()-t0)*1000)
    wide = c.command(o["gap"])
    for i, (x, r) in enumerate(o["stops"]):
        move.go(hand, x, r, wide, "approach", tolerance=.02 if i+1 < len(o["stops"]) else .006, allow=.03)
    move.go(hand, o["P"], o["R"], wide, "lower", tolerance=.004, allow=.012)
    width = move.go(hand, o["P"], o["R"], 0., "grasp", dwell=3)
    if move.done:
        return True
    if not .02 < width < min(.99, (o["wide"]+.03)/(2*c.OPEN)):
        move.go(hand, o["P"], o["R"], wide, "release", dwell=2)
        move.go(hand, o["pre"], o["R"], wide, "retract", allow=.05)
        raise Missed("nothing between the pads")
    X, Y, leg = s["X"], s["Y"], s["leg"]

    def follow(k, phase):
        for x, r, i in zip(X, Y, leg):
            if i == k and not move.done:
                now = move.go(hand, x, r, 0., phase, tolerance=.010, allow=.03)
                need(move.done or now > .02, "object lost on the way")
    follow(1, "lift")
    if move.done:
        return True
    ready = c.command(GAP)
    for i, (x, r) in enumerate(pull["stops"]):
        move.go(other, x, r, ready, "reach", tolerance=.02 if i+1 < len(pull["stops"]) else .006, allow=.03)
    move.go(other, pull["P"], pull["R"], ready, "touch", tolerance=.004, allow=.012)
    width = move.go(other, pull["P"], pull["R"], 0., "hold", dwell=3)
    need(move.done or width > .02, "no bar between the pads")
    n = best["front"][0]
    begin, opened = move.state(other)[0], 0.
    for x in pull["X"][1:]:
        width = move.go(other, x, pull["R"], 0., "pull", tolerance=.008, allow=.045)
        if move.done:
            return True
        need(width > .02, "bar lost")
        now = float((begin-move.state(other)[0]) @ n)
        if now < opened+.010:               # the drawer has met its stop
            break
        opened = now
    d["opened_m"] = opened
    need(opened > .10, "drawer did not open far enough")
    # Aim at the length that is really open.
    shift = np.r_[middle(best["front"], best["bar"], opened)-middle(best["front"], best["bar"], PULL), 0.]
    X = X+shift*(np.array(leg)[:, None] >= 2)
    follow(2, "transport")
    follow(3, "insert")
    if move.done:
        return True
    move.go(hand, X[-1], Y[-1], 1., "release", dwell=3)
    d["stored"] = True                      # what follows only gives the object time to settle
    top = next((X[-1]+[0, 0, z] for z in (.05, .03, .015) if c.solve(hand, X[-1]+[0, 0, z], Y[-1], obs.table_z)[1].any()), X[-1])
    for i in range(8):                      # the hand at the bar keeps the drawer open
        if not move.done:
            move.go(hand, top, Y[-1], 1., "wait" if i else "retract", allow=np.inf)
    return True


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"], frame = [], obs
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
        raise c.PlanningError(detail["looks"][-1].get("missed", "not stored"))
    return c.session(env, obs, obs.instruction, "drawer", run)
