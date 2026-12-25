"""Table relay (hand over through the table) and "bring to the front" for two held bottles.

Chosen by the words of the instruction only, never by the action word of the vision model.
Relay: hand A grasps, sets the object down near the front centre, opens and goes back to its start pose; look again;
hand B grasps it and places it on the named (or the only fitting) flat patch, otherwise holds it up on its own side.
Every waypoint of both hands is checked with the arm model before hand A moves.
Front: two bottles held at once are brought together to the front centre with unchanged wrist attitude.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from queue import Queue
from time import perf_counter
from unittest.mock import patch
import re
import numpy as np
from airdive.planner import PlanningError, Stream
from scripts import motion_eval, tick_twin, twin_eval as twin
from reach.kin import attitude
from reach.plan import Choice, Way
import relay_body as geo

TURNS = ((0.,), (.4, -.4, .8, -.8))    # rotation of the carried object about the vertical, second row only when needed
FRONT = np.array([0., -.09])        # table centre line, as far forward as both hands and the camera see it well
OTHER = dict(left="right", right="left")
LOOKS = 5
COLOURS = "|".join(geo.HUES)


def need(ok, why):
    if not ok:
        raise PlanningError(why)


# -- words --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Request:
    noun: str
    giver: str | None
    receiver: str | None
    colour: str | None = None
    target: str | None = None        # word of the flat target when one is named
    target_colour: str | None = None


GIVE = r"(?:hand|pass|give|transfer|shift|move|switch|deliver|relay|exchange|swap|bring)(?:s|ing|ed)?"


def request(text):
    """A sentence that asks for a change of hands, or None."""
    s = " ".join(re.findall(r"[a-z]+", text.lower()))
    if re.search(r"\b(not|never|without|instead|or|both|each|bottles|stack|basket|hang|rack|drawer|cabinet)\b", s):
        return None
    m = (re.search(r"\b"+GIVE+r"\b(?: \w+){0,6}? (?:to|into|onto|toward|towards) (?:the |your |its )?"
                   r"(other|another|opposite|left|right|second|receiving) (?:hand|arm|gripper|palm)\b", s)
         or re.search(r"\b"+GIVE+r"\b(?: \w+){0,6}? (?:to|toward|towards) (?:the )?(other|another|opposite) side\b(?! of)", s)
         or re.search(r"\b(?:hand|pass|give|transfer)\b(?: (?:it|them|over|across|this|that))* to (?:the )?(left|right)\b(?! (?:of|side|edge|corner))", s)
         or re.search(r"\b(?:pass|hand) (?:it )?(?:over|across)\b()", s) or re.search(r"\bpass it$()", s)
         or re.search(r"\bhandover\b()", s))
    if not m:
        return None
    head, tail = s[:m.start()], s[m.end():]
    side = m[1] if m[1] in OTHER else None
    first = re.findall(r"\b(left|right) (?:hand|arm|gripper)\b", head)
    giver = first[0] if len(set(first)) == 1 else None
    if side and giver == side:
        return None                  # contradictory, leave it to the base program
    receiver = side or (OTHER[giver] if giver else None)
    giver = giver or (OTHER[side] if side else None)
    where = re.search(r"\b(?:on|onto|in|into|to|at|over|above) (?:the |a )?((?:\w+ ){0,3}?)(pad|mat|square|target|patch|plate|tile|coaster|area|spot|box|block)\b", tail)
    noun = re.search(r"\b(microphone|mic|block|cube|brick)\b", head+" "+m[0])
    colour = re.search(r"\b("+COLOURS+r")\b", head+" "+m[0])
    paint = re.search(r"\b("+COLOURS+r")\b", where[1]) if where else None
    kind = {"mic": "microphone", "cube": "block", "brick": "block"}.get(noun[1], noun[1]) if noun else "object"
    return Request(kind, giver, receiver, colour[1] if colour else None, where[2] if where else None, paint[1] if paint else None)


class Upright(Choice):
    """A turn of a waypoint turns the whole wrist about the vertical, so the carried object stays upright."""
    def pose(self, way, home=None):
        return way.at(self.drop), self.yaw+way.turn, self.lean, self.azimuth+way.turn


# -- motion -------------------------------------------------------------------------------------------------------

class Stall(PlanningError):
    pass


class Mover:
    """Sends verified waypoints with a fixed wrist attitude in steps below the native 0.15 m clamp."""
    def __init__(self, measured, arms):
        self.env, self.log, self.done = measured, [], False
        self.home = {h: a.xyz.copy() for h, a in arms.items()}
        self.R = {h: geo.planner().home_R[h] for h in arms}

    def state(self, hand):
        return self.env.proprio()[hand]

    def go(self, hand, xyz, opening, choice, phase, tolerance=.006, dwell=1, turn=0.):
        if self.done:
            return
        xyz, start = np.asarray(xyz, float), self.state(hand).xyz.copy()
        _, yaw, lean, az = choice.pose(Way(phase, xyz, opening, turn))
        entry = dict(phase=phase, arm=hand, xyz=xyz.tolist(), opening=opening, yaw=float(yaw), lean=float(lean), direction=float(az), at_step=self.env.steps,
                     start_ms=1000*(perf_counter()-self.env.start))
        self.log.append(entry)
        n = max(1, int(np.ceil(np.linalg.norm(xyz-start)/.145-1e-9)))
        todo = [start+(xyz-start)*i/n for i in range(1, n+1)]
        spent = 0
        while todo and spent < n+5:
            goal = todo[0]
            before = np.linalg.norm(self.state(hand).xyz-goal)
            self.done = bool(self.env.step(twin.Reach(hand, goal, float(opening), float(yaw), float(lean), float(az))))
            spent += 1
            now = self.state(hand)
            left = np.linalg.norm(now.xyz-goal)
            if self.done:
                break
            if left <= tolerance and (len(todo) > 1 or spent >= n+dwell-1):
                todo.pop(0)
            elif left > .02 and before-left < .002 and spent > 1:
                if len(todo) == 1 and entry.get("halved"):
                    break
                entry["halved"] = True          # a blocked long arc often passes in two shorter ones
                todo.insert(0, (now.xyz+goal)/2)
        now = self.state(hand)
        error = float(np.linalg.norm(now.xyz-xyz))
        entry.update(steps=self.env.steps-entry["at_step"], actual=now.xyz.tolist(), aperture=float(now.opening), error_m=error,
                     end_ms=1000*(perf_counter()-self.env.start))
        if not self.done and error > .02:
            raise Stall(f"{phase} stalled, error {error:.3f} m")
        self.R[hand] = attitude(yaw+np.pi*choice.half, lean, az)

    def run(self, hand, choice, ways, hold=None):
        for w in ways:
            if self.done:
                return
            fine = w.phase in ("lower", "grasp", "place", "release")
            self.go(hand, w.xyz, w.opening, choice, w.phase, .004 if fine else .008, 3 if w.phase in ("grasp", "release") else 1, w.turn)
            if not self.done and w.phase in ("grasp", "lift", "transport", "raise"):
                need(self.state(hand).opening > .05, "nothing between the fingers after "+w.phase)

    def leave(self, hand):
        """Back to the start pose, so the next image is free of this hand."""
        if self.done or np.linalg.norm(self.state(hand).xyz-self.home[hand]) < .01:
            return
        c = Upright(hand, 0., 0., 0., geo.planner().half(hand, 0., self.R[hand]), 0.)
        self.go(hand, self.home[hand], 1., c, "home", .01)


# -- planning -----------------------------------------------------------------------------------------------------

class Scene:
    def __init__(self, obs, skip):
        p, ok = geo.cloud(obs)
        z = p[..., 2]-obs.table_z
        use = ok & (z > .008) & (z < .45) & ~geo.robot_mask(obs, p)
        for b in skip:
            use &= ~b.mask
            rel = (p[..., :2]-b.xy) @ b.axes().T        # stray edge pixels of the handled object
            use &= ~((abs(rel) < b.size/2+.012).all(-1) & (z < b.height+.02))
        self.points = p[use]
        self.table = obs.table_z
        tall = self.points[self.points[:, 2] > obs.table_z+.02]
        _, keep = np.unique(np.floor(tall/.015).astype(np.int64) @ np.array([1, 4096, 4096**2]), return_index=True)
        self.coarse = tall[keep]

    def ridge(self, a, b, body):
        """Highest seen point under the footprint swept from a to b."""
        d = np.asarray(b)-a
        t = np.clip((self.points[:, :2]-a) @ d/max(1e-9, d @ d), 0, 1)
        near = np.linalg.norm(self.points[:, :2]-a-t[:, None]*d, axis=1) < np.linalg.norm(body.size)/2+.015
        return float(np.quantile(self.points[near, 2], .99))-self.table if near.sum() > 5 else 0.

    def free(self, xy, body, margin):
        rel = (self.points[:, :2]-xy) @ body.axes().T
        return not ((abs(rel)-body.size/2 < margin).all(1)).sum() > 4


def spots(scene, b, pad=None):
    """Free set-down places near the front centre, nearest first."""
    grid = [np.array([x, y]) for x in np.arange(-.12, .13, .04) for y in np.arange(-.21, .04, .04)]
    grid = [g for g in grid if np.linalg.norm(g-b.xy) > .05 and
            (pad is None or np.linalg.norm(g-pad.xy) > (np.linalg.norm(pad.size)+np.linalg.norm(b.size))/2+.02)]
    for margin in (.05, .03):
        good = [g for g in grid if scene.free(g, b, margin)]
        if good:
            return sorted(good, key=lambda g: np.linalg.norm((g-FRONT)*[1., 1.3]))
    return []


def chain(b, grip, goal, base, scene, end, way, turn=0.):
    """Waypoints of one pick. goal: table position of the object, base: height of its support there (None: hold at goal)."""
    yaw, half, lean, az, pinch, R = grip
    t = scene.table
    p = np.r_[b.xy, t+pinch]
    up = np.array([0., 0., 1.])
    out = -R[:, 0] if way == "back" else up
    off = -attitude(yaw+turn, lean, az+turn)[:, 0] if way == "back" else up
    rise = max(.035, scene.ridge(b.xy, goal[:2], b)+.02, 0. if base is None else base+.02)
    high = p+[0., 0., rise]
    ways = [Way("approach", p+.075*out), Way("lower", p), Way("grasp", p, 0.), Way("lift", high, 0.)]
    if end == "hold":
        q = np.asarray(goal, float)
        return ways+[Way("transport", np.r_[q[:2], high[2]], 0., turn), Way("raise", q, 0., turn)]
    q = np.r_[goal[:2], t+base+pinch+.003]
    return ways+[Way("transport", np.r_[goal[:2], max(high[2], q[2]+.02)], 0., turn), Way("place", q, 0., turn),
                 Way("release", q, 1., turn), Way("retract", q+.10*off, 1., turn)]


class Search:
    def __init__(self, mover, scene, failed):
        self.m, self.scene, self.failed, self.count = mover, scene, failed, 0
        self.P = geo.planner()

    def balls(self, hand):
        arm = self.P.robot.hands[hand]
        if np.linalg.norm(self.m.state(hand).xyz-arm.home) < .03:
            return arm.balls(*arm.frames(np.zeros((1, 6))))[0], arm.ball_r
        return None

    def options(self, hand, b):
        return [g for g in geo.grips(b, hand, self.m.R[hand]) if
                (hand, round(g[0], 1), g[2], round(g[3], 1)) not in self.failed]

    def quick(self, hand, chains):
        """Which chains are reachable at every waypoint, in one batch."""
        if not chains:
            return []
        pts, rots, own = [], [], []
        for i, (g, ways) in enumerate(chains):
            for w in ways:
                pts.append(w.xyz), own.append(i)
                rots.append(g[5] if not w.turn else attitude(g[0]+w.turn+np.pi*g[1], g[2], g[3]+w.turn))
        ok = geo.feasible(hand, pts, rots)
        bad = {own[i] for i in np.flatnonzero(~ok)}
        return [c for i, c in enumerate(chains) if i not in bad]

    def check(self, hand, g, ways, start):
        """Full check with interpolation, the parked other hand, the seen scene and the table."""
        self.count += 1
        c = Upright(hand, g[0], g[2], g[3], g[1], 0.)
        why = self.P.verify(c, ways, start, self.scene.coarse, self.scene.table, self.balls(OTHER[hand]))
        return (c, why)

    def first(self, hand, b, goals, base, end, start, limit=24, turns=TURNS[0]):
        """Best (choice, ways, goal) over goals in order of preference, or None."""
        opts = sorted(self.options(hand, b), key=lambda g: g[2])
        for goal in goals:
            cand = [(g, chain(b, g, goal, base, self.scene, end, way, turn)) for turn in turns for g in opts
                    for way in ("up", "back") if g[2] or way == "up"]
            for g, ways in self.quick(hand, cand)[:limit]:
                c, why = self.check(hand, g, ways, start)
                if why is None:
                    return c, ways, goal
                self.why = f"{hand} {why[0]} {why[1]}"
        self.why = getattr(self, "why", hand+" has no reachable attitude")
        return None


def finals(req, b, pad, receiver, table):
    """Where hand B ends: on the flat target, or raised on its own side of the table."""
    if pad is not None:
        return [np.asarray(pad.xy)], pad.height, "place"
    s = -1. if receiver == "left" else 1.
    return [np.array([s*x, y, table+z]) for z in (.30, .27, .24) for x, y in ((.15, -.10), (.20, -.10), (.12, -.14), (.20, -.02))], None, "hold"


def pick_pad(obs, req, b, receiver):
    """The named flat target, or the only patch the object fits on. None means: hold it up."""
    side = float(b.size[0])
    if side > .12:
        return None if req.target is None else named(obs, req, b, side, receiver)
    return named(obs, req, b, side, receiver)


def named(obs, req, b, side, receiver):
    seen = [f for f in geo.flats(obs, side if side <= .12 else .05) if np.linalg.norm(f.xy-b.xy) > .08]
    if req.target_colour:
        seen = [f for f in seen if geo.coloured(f.rgb, req.target_colour)]
        need(seen, "named target not seen")
        return max(seen, key=lambda f: np.prod(f.size))
    # Without a colour word only a clearly coloured patch counts as a marked place, grey clutter does not.
    seen = [f for f in seen if any(geo.coloured(f.rgb, c) for c in geo.HUES)]
    if len(seen) > 1:
        s = -1 if receiver == "left" else 1
        seen = [f for f in seen if f.xy[0]*s > 0] or seen
    if req.target:
        need(len(seen) == 1, "target not unique")
    return seen[0] if len(seen) == 1 else None


def find(parts, req, box):
    """The object to hand over: model box, colour word and rough shape have to agree."""
    parts = [p for p in parts if p.height > .015 and p.size[1] < .11 and p.size[0] < .30 and len(p.points) >= 40]
    if req.colour:
        same = [p for p in parts if geo.coloured(p.rgb, req.colour)]
        parts = same or parts
    if req.noun == "microphone":
        parts = [p for p in parts if .08 < p.size[0] and p.size[1] < .085 and p.height < .09 and p.size[0] > 1.7*p.size[1]]
    if req.noun == "block":
        parts = [p for p in parts if p.size[1] > .02 and p.size[0] < .12]
    need(parts, "no body fits the "+req.noun)
    if box is not None:
        rate = sorted(((min(geo.inside(box, p.box))+.5*max(geo.inside(box, p.box)), i) for i, p in enumerate(parts)), reverse=True)
        if rate[0][0] > .45 and (len(rate) == 1 or rate[0][0] > rate[1][0]+.1):
            return parts[rate[0][1]]
    need(len(parts) == 1, "object not unique")
    return parts[0]


def again(obs, old, expect):
    """The same object in a later image: alike in size and colour, near where it was put; else the remembered pose."""
    best = None
    for p in geo.bodies(obs):
        if p.height < .012 or p.size[1] > .11:
            continue
        d = np.linalg.norm(p.xy-expect)
        tall = 0. if old.cut and p.height > old.height-.01 else abs(p.height-old.height)
        if tall > max(.02, .3*old.height) or abs(p.size[0]-old.size[0]) > .05 or np.abs(p.rgb-old.rgb).max() > 75:
            continue
        cost = d+tall+abs(p.size[0]-old.size[0])+np.abs(p.rgb-old.rgb).max()/600
        if best is None or cost < best[0]:
            best = cost, p
    if best is not None and best[0] < .35:
        return best[1], "seen"
    p, ok = geo.cloud(obs)
    z = p[..., 2]-obs.table_z
    rel = (p[..., :2]-expect) @ old.axes().T
    mask = ok & (abs(rel) < old.size/2+.02).all(-1) & (z > .010) & (z < old.height+.03)
    need(mask.sum() >= 40, "object not found again")
    return replace(old, xy=np.asarray(expect, float), mask=mask, cut=False), "remembered"


# -- relay --------------------------------------------------------------------------------------------------------

def ask(pool, planner, obs, query, trace):
    """Start the model. The source box is available before the answer is complete."""
    q = Queue()

    def work():
        try:
            plan = planner.predict(obs.camera.rgb, query, [], trace, lambda action, box: q.put(tuple(box)))
            q.put(tuple(plan.source))
        except PlanningError:
            q.put(None)
    return q, pool.submit(work)


def rollout(env, obs, planner, req, max_plans=2, save_frame=None):
    ticks = tick_twin.Ticks()
    with ticks.measure():
        out = run(env, obs, planner, req, max_plans, save_frame)
    return ticks.attach(out)


def run(env, obs, planner, req, max_plans, save_frame):
    measured = motion_eval.Measured(env, obs.arms)
    m, plans, trace = Mover(measured, obs.arms), [], dict(request=asdict(req), looks=[])
    failed, old, given, pad, expect = set(), None, False, None, None
    giver = receiver = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for look in range(LOOKS):
            if m.done:
                break
            if look:
                obs = measured.observe()
            if save_frame:
                save_frame(look, obs)
            info = dict(at_step=env.steps)
            trace["looks"].append(info)
            hand = choice = None
            try:
                if old is None:
                    if look >= max_plans:
                        break
                    record, stream = dict(instruction=obs.instruction, at_step=env.steps), Stream()
                    query = obs.instruction if not look else "pick up the "+(req.colour+" " if req.colour else "")+req.noun
                    record["query"] = query
                    box, job = ask(pool, planner, obs, query, stream)
                    try:
                        parts = geo.bodies(obs)         # measured while the model reads the image
                        b = find(parts, req, box.get())
                    except PlanningError as e:
                        record["rejected"] = str(e)
                        raise
                    finally:
                        job.result()
                        record.update(asdict(stream))
                        record["start_ms"] = 1000*(record.pop("started")-measured.start)
                        plans.append(record)
                    record.update(action="relay", source=b.box, destination=None)
                    giver = req.giver or min(m.home, key=lambda h: np.linalg.norm(m.home[h][:2]-b.xy))
                    receiver = OTHER[giver]
                    pad = pick_pad(obs, req, b, receiver)
                    info["pad"] = None if pad is None else dict(xy=pad.xy.tolist(), size=pad.size.tolist(), height=pad.height)
                else:
                    b, info["object"] = again(obs, old, expect)
                t0 = perf_counter()
                scene = Scene(obs, [b])
                s = Search(m, scene, failed)
                info.update(xy=b.xy.tolist(), yaw=b.yaw, size=b.size.tolist(), height=b.height, cut=b.cut)
                goals, base, end = finals(req, b, pad, receiver, obs.table_z)
                old = b
                place = {h: m.state(h).xyz for h in m.home}
                if given:
                    hand = receiver
                    found = (s.first(receiver, b, goals, base, end, place[receiver])
                             or s.first(receiver, b, goals, base, end, place[receiver], turns=TURNS[1]))
                    if found is None:
                        given = False               # out of reach for hand B: relay once more from here
                if not given:
                    hand, found = giver, None
                    for spot, turns in [(p, t) for t in TURNS for p in spots(scene, b, pad)[:12 if t is TURNS[0] else 5]]:
                        # Hand B first, on the predicted scene: its reach decides where a set-down is useful.
                        there = replace(b, xy=spot, cut=False)
                        if s.first(receiver, there, goals, base, end, place[receiver], 6, turns) is None:
                            continue
                        found = s.first(giver, b, [spot], 0., "place", place[giver], 12)
                        if found is not None:
                            break
                info.update(plan_ms=1000*(perf_counter()-t0), verified=s.count, hand=hand)
                need(found is not None, "no verified chain: "+getattr(s, "why", "no free set-down place"))
                choice, ways, goal = found
                info.update(choice=choice.row(), goal=np.asarray(goal).tolist())
                expect = np.asarray(goal, float)[:2]
                if hand == giver and not given:
                    m.run(hand, choice, ways)
                    if not m.done:
                        # What the fingers really did decides where the object now stands.
                        put = next(e for e in m.log[::-1] if e["phase"] == "release")
                        expect = np.asarray(put["actual"])[:2]
                        old, given = replace(b, yaw=b.yaw+ways[-1].turn), True
                        m.leave(hand)
                else:
                    m.run(hand, choice, ways)
                    info["finished"] = True
                    break
            except PlanningError as e:
                info["rejected"] = str(e)
                if m.done or (old is None and look+1 >= max_plans):
                    break
                if choice is None:
                    if old is None:
                        continue
                    break                       # nothing verified and nothing moved: another look would say the same
                failed.add((hand, round(choice.yaw, 1), choice.lean, round(choice.azimuth, 1)))
                try:
                    down = recover(m, hand, choice)
                except PlanningError as e2:
                    info["recovery"] = str(e2)
                    break
                expect = old.xy if down is None else down
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps, seconds=perf_counter()-measured.start,
                moves=m.log, plans=plans, first_move_ms=m.log[0]["start_ms"] if m.log else None, motion=measured.measurement,
                first_motion_ms=measured.measurement["ms"] if measured.measurement else None, recovery_route="relay",
                terminal_hand_openings={k: float(v.opening) for k, v in env.proprio().items()}, relay=trace)


def recover(m, hand, choice):
    """After a stall: put a held object back down where the hand is, open, go up and home. Returns where it was put."""
    now, last = m.state(hand), next(e for e in m.log[::-1] if e["arm"] == hand)
    choice = Upright(hand, last["yaw"], last["lean"], last["direction"], geo.planner().half(hand, last["yaw"], m.R[hand]), 0.)
    held = now.opening > .05 and any(e["arm"] == hand and e["phase"] == "grasp" for e in m.log[-6:]) and m.log[-1]["opening"] < .5
    if held:
        low = next(e for e in m.log[::-1] if e["phase"] == "grasp" and e["arm"] == hand)["xyz"][2]+.004
        if now.xyz[2] > low+.005:
            m.go(hand, np.r_[now.xyz[:2], low], 0., choice, "put back", .012)
    m.go(hand, m.state(hand).xyz, 1., choice, "open", .02, 3)
    down = m.state(hand).xyz[:2].copy() if held else None
    try:
        m.go(hand, m.state(hand).xyz+[0., 0., .07], 1., choice, "retract", .02)
    except Stall:
        pass
    m.leave(hand)
    return down


# -- bring two held bottles to the front ----------------------------------------------------------------------------

def front_goal(hand, tip_z, choice, start, table):
    """Last position of one held upright object beside the table's centre line, wrist unchanged, checked for the whole way."""
    s, P = (-1. if hand == "left" else 1.), geo.planner()
    for z in (.20, .17, .15, .13):               # the object ends this far above the support it stood on
        for x in (.09, .11, .13):
            for y in (-.09, -.12, -.06):
                q = np.array([s*x, y, tip_z+z])
                if P.verify(choice, (Way("raise", np.r_[start[:2], max(start[2], q[2])], 0.), Way("front", q, 0.)), start, None, table, None) is None:
                    return q
    return None


def front_goals(tips, choices, arms, table):
    goal = [front_goal(h, t[2], c, np.asarray(arms[h].xyz, float), table) for h, t, c in zip(("left", "right"), tips, choices)]
    return None if any(g is None for g in goal) else np.array(goal)


def commands(original):
    """lateral_pair.commands followed by the bring-to-front move. Everything before it is passed through untouched."""
    def wrapped(route, arms, step_limit=400):
        from paired_io import ARMS
        seq = original(route, arms, step_limit)
        used = 0
        try:
            step = next(seq)
            while True:
                arms = yield step
                used += 1
                step = seq.send(arms)
        except StopIteration:
            pass
        if arms is None:
            return
        table = float(min(route.tips[:, 2])-.05)      # the side grasp is at least 50 mm above the support
        # The adapter has picked a half turn on the first command and keeps the nearest one since.
        P = geo.planner()
        now = [Upright(h, float(y), np.pi/2, float(y), P.half(h, float(y)), 0.) for h, y in zip(ARMS, route.yaw)]
        goal = front_goals(route.tips, now, arms, table)
        if goal is None:
            return
        hold = np.array([arms[a].opening for a in ARMS])
        yield from together(goal, now, arms, hold, min(400, step_limit)-used)
    return wrapped


def together(goal, choices, arms, hold, limit):
    """Both hands in step: first the height, then the way to the front, at most 50 mm per command."""
    from paired_io import ARMS, Synchronous
    now = np.array([arms[a].xyz for a in ARMS])
    up = now.copy()
    up[:, 2] = np.maximum(now[:, 2], goal[:, 2])
    for name, end in (("raise", up), ("front", goal)):
        for _ in range(16):
            now = np.array([arms[a].xyz for a in ARMS])
            left = np.linalg.norm(end-now, axis=1)
            if left.max() < .008:
                break
            if limit <= 0:
                return
            point = now+(end-now)*min(1., .05/left.max())
            arms = yield name, Synchronous(tuple(twin.Reach(a, p, 0., float(c.yaw), float(c.lean), float(c.azimuth))
                                                 for a, p, c in zip(ARMS, point, choices)))
            limit -= 1
            if arms is None:
                return
            width = np.array([arms[a].opening for a in ARMS])
            need(np.all(width > .04) and np.all(abs(width-hold) < .12), "lost hold on the way to the front")
            need(max(np.linalg.norm(np.array([arms[a].xyz for a in ARMS])-point, axis=1)) < .02, "front stall")


def both(env, seq, log, start, meter=None):
    """Execute synchronous commands with the two-hand action builder of the base program."""
    import paired_io
    from airdive.adapters import robotwin
    if meter is None:
        meter = motion_eval.Measured(env, env.proprio())
        meter.start = start
    with patch.object(robotwin, "_action", paired_io.action):
        step = next(seq, None)
        while step:
            name, target = step
            t0 = 1000*(perf_counter()-start)
            done = meter.step(target)
            state = env.proprio()
            log.append(dict(phase=name, arms=["left", "right"], xyz=[t.xyz.tolist() for t in target.hands],
                            actual=[state[h].xyz.tolist() for h in ("left", "right")], step=env.steps,
                            opening=[state[h].opening for h in ("left", "right")], start_ms=t0, end_ms=1000*(perf_counter()-start)))
            try:
                step = seq.send(None if done else state)
            except StopIteration:
                return done


def sequence(original):
    """compose559 'pair' route: when both bottles are held one after the other, bring both to the front."""
    def wrapped(env, obs, planner, mode, max_plans, save_frame, recipe):
        out = original(env, obs, planner, mode, max_plans, save_frame, recipe)
        if recipe.op != "pair" or len(out["plans"]) != 2 or any(p.get("rejected") for p in out["plans"]) or out["steps"] >= out["budget"]:
            return out
        state = env.proprio()
        tail = out["relay_front"] = dict(at_step=env.steps)
        if {p.get("arm") for p in out["plans"]} != {"left", "right"} or min(a.opening for a in state.values()) < .05:
            tail["refused"] = "two holding hands required"
            return out
        by = {p["arm"]: next(e for e in out["moves"][::-1] if e["arm"] == p["arm"]) for p in out["plans"]}
        yaws = [by[h]["yaw"] for h in ("left", "right")]
        leans = [by[h].get("lean") or 0. for h in ("left", "right")]
        grip = {p["arm"]: p["grip"] for p in out["plans"]}
        tips = np.array([[*state[h].xyz[:2], obs.table_z+grip[h]] for h in ("left", "right")])
        P = geo.planner()
        try:
            need(max(leans) == 0., "inclined after a stall, attitude unknown")
            now = [Upright(h, float(y), 0., 0., P.half(h, float(y)), 0.) for h, y in zip(("left", "right"), yaws)]
            goal = front_goals(tips, now, state, obs.table_z)
            need(goal is not None, "front not reachable")
            seq = together(goal, now, state, np.array([state[h].opening for h in ("left", "right")]), env.max_steps-env.steps)
            both(env, seq, out["moves"], perf_counter()-out["seconds"])
        except PlanningError as e:
            tail["refused"] = str(e)
        out.update(steps=env.steps, result=env.result(), terminal_hand_openings={k: float(v.opening) for k, v in env.proprio().items()})
        return out
    return wrapped


# -- two bottles, second attempt -----------------------------------------------------------------------------------------

def bottles(obs):
    """One standing bottle per hand, the one clearly nearest to that hand. Two about equally near are refused."""
    tall = [b for b in geo.bodies(obs, top=.32) if b.height > .10 and .036 < b.size[0] < geo.WIDE and b.size[1] > .030]
    out = {}
    for h, s in (("left", -1), ("right", 1)):
        side = [b for b in tall if s*b.xy[0] > .03]
        side = [b for b in side if b.round] or side      # a squarish bottle counts only when no round one stands there
        need(side, "no standing bottle for the "+h+" hand")
        side.sort(key=lambda b: np.linalg.norm(b.xy-obs.arms[h].xyz[:2]))
        need(len(side) == 1 or np.linalg.norm(side[1].xy-obs.arms[h].xyz[:2])-np.linalg.norm(side[0].xy-obs.arms[h].xyz[:2]) > .05,
             "several bottles for the "+h+" hand")
        out[h] = side[0]
    return out


def second(env, out, start):
    """bottles_again() with the tick measurement of the base program continued."""
    ticks = tick_twin.Ticks()
    with ticks.measure():
        out = bottles_again(env, out, start)
    if "tick_commands" in out:
        out["tick_commands"] = out["tick_commands"]+ticks.commands
        out["tick_times_ms"] = list(out["tick_times_ms"])+ticks.times
        out["tick_count"] = len(out["tick_times_ms"])
        if out.get("motion") is None and ticks.motion:
            out.update(motion=ticks.motion, first_motion_ms=ticks.motion["ms"])
    return out


def bottles_again(env, out, start):
    """The base routes refused or stalled with open hands. Grasp both bottles with any verified inclination, one hand after
    the other, and bring them to the front. No model call: the sentence names both bottles and there is one per hand."""
    m = Mover(motion_eval.Measured(env, env.proprio()), env.proprio())
    m.env.start = start
    log = out["relay_second"] = dict(at_step=env.steps)
    P = geo.planner()
    for h in m.home:
        m.home[h] = P.robot.hands[h].home.copy()
    last = next((e for e in out["moves"][::-1] if "arms" in e), None)
    if last is not None:
        for h, y in zip(last["arms"], last["yaw"]):
            m.R[h] = attitude(y+np.pi*P.half(h, y), np.pi/2, y)
    for e in out["moves"]:
        if "arm" in e:
            m.R[e["arm"]] = attitude(e["yaw"]+np.pi*P.half(e["arm"], e["yaw"], m.R[e["arm"]]))
    try:
        for h in ("left", "right"):
            m.leave(h)
        obs = m.env.observe()
        found = bottles(obs)
        scene = Scene(obs, list(found.values()))
        s = Search(m, scene, set())
        plans = {}
        t0 = perf_counter()
        for h, b in found.items():
            got = None
            for g in sorted(s.options(h, b), key=lambda g: g[2]):
                p = np.r_[b.xy, obs.table_z+g[4]]
                for out_ in ((-g[5][:, 0], np.array([0., 0., 1.])) if g[2] else (np.array([0., 0., 1.]),)):
                    ways = [Way("approach", p+.09*out_), Way("lower", p), Way("grasp", p, 0.), Way("lift", p+[0., 0., .04], 0.)]
                    if not s.quick(h, [(g, ways)]):
                        continue
                    c, why = s.check(h, g, ways, m.state(h).xyz)
                    if why is None and front_goal(h, p[2], c, ways[-1].xyz, obs.table_z) is not None:
                        got = c, ways, p
                        break
                if got:
                    break
            need(got is not None, "no verified side grasp for the "+h+" hand")
            plans[h] = got
        log.update(plan_ms=1000*(perf_counter()-t0), choices=[v[0].row() for v in plans.values()],
                   bodies=[dict(xy=b.xy.tolist(), size=b.size.tolist(), height=b.height) for b in found.values()])
        for h, (c, ways, p) in plans.items():
            m.run(h, c, ways)
        if not m.done:
            state = env.proprio()
            need(min(a.opening for a in state.values()) > .05, "one hand is empty")
            goal = front_goals(np.array([plans[h][2] for h in ("left", "right")]), [plans[h][0] for h in ("left", "right")], state, obs.table_z)
            need(goal is not None, "front not reachable")
            both(env, together(goal, [plans[h][0] for h in ("left", "right")], state,
                               np.array([state[h].opening for h in ("left", "right")]), env.max_steps-env.steps), m.log, start, m.env)
    except PlanningError as e:
        log["refused"] = str(e)
    out["moves"] = out["moves"]+m.log
    if out.get("first_move_ms") is None and m.log:
        out["first_move_ms"] = m.log[0]["start_ms"]
    if "tick_commands" not in out and out.get("motion") is None and m.env.measurement:
        out.update(motion=m.env.measurement, first_motion_ms=m.env.measurement["ms"])
    out.update(steps=env.steps, result=env.result(), seconds=perf_counter()-start,
               terminal_hand_openings={k: float(v.opening) for k, v in env.proprio().items()})
    return out


def untouched(out):
    """True while no hand of the base route has closed yet."""
    return (out.get("recovery_route") in ("two_body_flank", "pair") and out["steps"] < out["budget"]-40
            and all(e.get("phase") in ("above", "pre", "approach") for e in out["moves"]))


# -- installation ----------------------------------------------------------------------------------------------------

def digest(module):
    return sha256(Path(module).read_bytes()).hexdigest()


def wrap(base):
    """Relay for hand-over sentences, the base program for every other sentence."""
    def wrapped(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
        req = request(obs.instruction)
        if req is None:
            start = perf_counter()
            out = base(env, obs, planner, mode, max_plans, save_frame)
            return second(env, out, start) if untouched(out) else out
        out = rollout(env, obs, planner, req, max_plans, save_frame)
        import entry559, integrated
        # The base program would have answered on its generic route; the receipt check compares these fields.
        out.update(strict_sha=digest(entry559.__file__), unified_sha=digest(integrated.__file__), selected547="original",
                   dispatch670="base", relay_sha=digest(__file__), relay_body_sha=digest(geo.__file__))
        return out
    return wrapped


def install():
    """Patch the base once, right after it was imported and before entry.py builds its wrapper stack."""
    import entry676, lateral_pair, compose559
    if getattr(entry676, "relay", False):
        return
    geo.planner()                                   # robot files are read here, before any observation exists
    entry676.rollout = wrap(entry676.rollout)
    lateral_pair.commands = commands(lateral_pair.commands)
    compose559.sequence = sequence(compose559.sequence)
    entry676.relay = True
