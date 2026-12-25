"""Take a hammer by the middle of its handle and bring its face down on a block.

What the recorded losses of the older skill showed (five starts, 0 wins):
  two lost the hammer while lifting or turning it. The jaws had closed on the upper half of the handle, the opening kept
      shrinking and then went to zero: a round top squeezed out of the pads. Here the pads go to half the height between
      the top of the handle and the table, and the hand keeps the attitude it took the hammer with, so nothing swings.
  one stopped on a circle fit to the hidden striking face, one on a model box that missed the hammer in a cut-out picture,
      one was never sent to the skill because the sentence does not name the block.
Here the shape alone decides when exactly one hammer and one block are seen. The model is asked, on the whole picture,
only when there are several.
The face is hidden from the camera, so its place is known to about a centimetre. The skill therefore comes down, and if
the episode goes on, lifts a little and comes down again next to it, along the handle first because the hammer can only
pivot about the line between the pads. Dropped hammers are looked for and taken again.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree

import contact5 as c
from contact5 import PlanningError, UP, need

VERB = r"(?:strike|strikes|beat|beats|hit|hits|pound|smash|tap|bang|knock|whack|use it on)"
HOVER = .030
SHIFTS = ((0, 0), (.014, 0), (-.014, 0), (.028, 0), (-.028, 0), (0, .014), (0, -.014), (.014, .014), (.014, -.014), (-.014, .014), (-.014, -.014),
          (.042, 0), (-.042, 0), (.028, .014), (.028, -.014), (-.028, .014), (-.028, -.014))


class Missed(PlanningError):
    pass


def select(text):
    s = c.words(text)
    if re.search(r"\b(not|never|without|except|instead|or|nail polish|toy box|into|basket|beside|left of|right of|next to)\b", s):
        return False
    tool = re.search(r"\b(?:hammer|mallet)\b", s)
    if not tool:
        return False
    if re.search(r"\b"+VERB+r"\b", s):
        return True
    return bool(re.search(r"\bhammer (?:the )?(?:\w+ )?(?:block|cube|peg|nail)$", s) and len(re.findall(r"\bhammer\b", s)) > 1)


@dataclass
class Tool:
    grip: np.ndarray            # between the pads
    axis: np.ndarray            # horizontal unit vector from the butt to the head
    width: float                # handle across
    top: float                  # handle above the table at the grip
    marks: list                 # points of the head that may be the striking face, best first
    length: float
    mask: np.ndarray
    peak: float = 0.
    note: dict = field(default_factory=dict)


def parts(p, ok, table, low=.004):
    z = p[..., 2]-table
    n, lab, st, _ = cv2.connectedComponentsWithStats((ok & (z > low) & (z < .33)).astype(np.uint8))
    h, w = z.shape
    for i in range(1, n):
        x, y, a, b, k = st[i]
        if k < 95 or min(x, y, w-x-a, h-y-b) < 1:
            continue
        yield lab == i


def hammer(p, mask, table, standing=True, strict=True):
    """standing: head upright on its face, the usual way a hammer lies. Otherwise it lies flat on its side."""
    q = p[mask]
    z = q[:, 2]-table
    xy = q[:, :2]
    ev, u = np.linalg.eigh(np.cov(xy.T))
    need(ev[1] > (6 if standing else 2.5)*ev[0], "not long")
    axis = u[:, 1]
    for turn in range(3):
        a = xy @ axis
        lo, hi = np.quantile(a, [.003, .997])
        L = hi-lo
        need(.10 < L < .33, "length")
        s = (a-lo)/L
        if turn == 0:
            b = xy @ [-axis[1], axis[0]]
            bulk = []
            for e in (s < .30, s > .70):
                need(e.sum() > 12, "an end is not seen")
                bulk.append(float(np.quantile(z[e], .97)) if standing else float(np.ptp(np.quantile(b[e], [.02, .98]))))
            need(max(bulk) > 1.4*min(bulk), "no head")
            if bulk[0] > bulk[1]:
                axis = -axis
            continue
        shaft = (s > .10) & (s < .55)
        need(shaft.sum() > 60, "handle not seen")
        ev, u = np.linalg.eigh(np.cov(xy[shaft].T))
        need(ev[1] > 5*ev[0], "handle not straight")
        axis = u[:, 1]*np.sign(u[:, 1] @ axis)
    side = np.array([-axis[1], axis[0]])
    a, b = xy @ axis, xy @ side
    lo, hi = np.quantile(a, [.003, .997])
    L = hi-lo
    s = (a-lo)/L
    shaft = (s > .20) & (s < .55)
    b0, b1 = np.quantile(b[shaft], [.015, .985])
    width, mid = float(b1-b0), float(b0+b1)/2
    need(.008 < width < .050, "handle width")
    head = s > .60
    peak = float(np.quantile(z[head], .99))
    at = lo+(.48 if standing else .40)*L
    cross = np.abs(a-at) < .010
    need(cross.sum() > 15, "handle hidden at the grip")
    top = float(np.quantile(z[cross], .95))
    marks = []
    if standing:
        need(.055 < peak < .20 and peak > top+.020, "head not raised")
        foot = (s > .70) & (z < .026)
        seen = foot.sum() >= 6 and z[foot].min() < .014
        need(seen or not strict, "foot of the head not seen")
        x, y = (a[foot], b[foot]-mid) if seen else (np.full(6, hi-.006), np.zeros(6))
        r = float(np.clip(np.ptp(np.quantile(y, [.02, .98]))/2, .006, .020))
        # The camera sees one side of a round foot. Its middle lies one radius behind the nearest seen edge.
        order = np.sort(x)
        near, far = order[:3].mean(), order[-3:].mean()
        marks.append((float(max(near+r, far-r) if far-near < 2*r else (near+far)/2), 0., 0.))
    else:
        need(peak < .075, "not flat")
        e = s > .72
        v0, v1 = np.quantile(b[e]-mid, [.01, .99])
        need(v1-v0 > 1.5*width, "no head across")
        for v, sign in ((v0, 1), (v1, -1)):
            m = e & (np.abs(b-mid-v) < .012)
            marks.append((float(np.median(a[m])), float(v+sign*.010), float(np.median(z[m]))/2, int(m.sum())))
        marks = [m[:3] for m in sorted(marks, key=lambda m: -m[3])]      # the blunt end shows more surface than the claw
    grip = np.r_[axis*at+side*mid, table+max(.5*top, .0135)]
    pts = [np.r_[axis*x+side*(mid+y), table+h] for x, y, h in marks]
    return Tool(grip, axis, width, top, pts, float(L), mask, peak, dict(standing=standing, width=width, top=top, peak=peak, length=float(L)))


def noun(text):
    hit = re.search(r"\bthe ((?:(?!the\b)\w+ ){0,5}?(?:hammer|mallet)(?: for \w+| with \w+ \w+)?)", c.words(text))
    return hit[1] if hit else "hammer"


def _box(mask):
    h, w = mask.shape
    y, x = np.nonzero(mask)
    return tuple(float(v) for v in (x.min()*1000/w, y.min()*1000/h, (x.max()+1)*1000/w, (y.max()+1)*1000/h))


def _inside(mask, box):
    from scripts import twin_eval as twin
    return float(twin.overlap(_box(mask), box)) if box is not None else 0.


def scene(obs, log, flat):
    import shape
    p, ok = c.cloud(obs)
    p = np.where(ok[..., None], p, np.nan)
    live = ok & ~c.own_hands(obs, p)
    tools, blocks = [], []
    for m in parts(p, live, obs.table_z):
        for standing in ((True, False) if flat else (True,)):
            try:
                tools.append(hammer(p, m, obs.table_z, standing, not flat))
                break
            except PlanningError as e:
                if m.sum() > 300:
                    log.append(dict(pixels=int(m.sum()), box=[round(v) for v in _box(m)], no=str(e)))
        try:
            blocks.append(shape.block(p[m], m, _box(m), obs.table_z))
        except shape.Refuse:
            pass
    return p, live, tools, blocks


def choose(env, obs, move, plans, planner, tools, blocks, memory):
    if len(tools) > 1 and memory.get("tool") is not None:
        old = memory["tool"]
        tools = sorted(tools, key=lambda t: abs(t.length-old.length)/.05+np.linalg.norm(t.grip[:2]-memory["lost"][:2])/.15)[:1]
    if len(tools) > 1:
        box = c.ask(planner, obs, "grab the "+noun(obs.instruction), plans, move.tracked, env)
        tools = sorted(tools, key=lambda t: -_inside(t.mask, box))
        if not (_inside(tools[0].mask, box) > .25 and _inside(tools[1].mask, box) < .12):
            # No help from the model: the one both hands reach most easily, which is where a robot is given its tool.
            tools = sorted(tools, key=lambda t: sum(np.linalg.norm(t.grip[:2]-a.xyz[:2]) for a in obs.arms.values()))
            memory["guessed"] = True
    need(len(tools) > 0, "no hammer")
    if len(blocks) > 1:
        box = c.ask(planner, obs, "grab the block", plans, move.tracked, env)
        blocks = sorted(blocks, key=lambda b: -_inside(b.silhouette, box))
        need(_inside(blocks[0].silhouette, box) > .3 and _inside(blocks[1].silhouette, box) < .15, "several blocks")
    need(len(blocks) > 0, "no block")
    return tools[0], blocks[0]


def plan(obs, p, live, tool, face, state, hands, log):
    """Hand and wrist for grip, way and every strike, checked in the arm model before the first command."""
    table = obs.table_z
    use = live & (p[..., 2] > table+.006)
    tree = cKDTree(p[use])
    f, g = np.r_[tool.axis, 0.], np.array([-tool.axis[1], tool.axis[0], 0.])
    q = p[use]
    outline = c.body(.090)
    # Lift over everything on the way, the block and the hammer's own height included.
    mark = tool.marks[0]
    a, b = mark[:2], face[:2]
    rest = p[use & ~tool.mask]
    t = np.clip((rest[:, :2]-a) @ (b-a)/max(1e-9, (b-a) @ (b-a)), 0, 1)
    lane = np.linalg.norm(rest[:, :2]-a-t[:, None]*(b-a), axis=1) < .05
    over = max(face[2]-table+HOVER, float(np.quantile(rest[lane, 2], .995)-table+.02) if lane.any() else 0.)
    over = float(min(over, .16))
    log.update(over=over, reasons={})
    best = None
    for hand in hands:
        p0, R0 = state[hand]
        for lean in (0., -.20, .20, -.40, .40):
            x = -np.cos(lean)*UP+np.sin(lean)*f
            for half in (1., -1.):
                R = c.axes(x, half*g)
                d = (q-tool.grip) @ R
                near = (np.abs(d[:, 1]) < .044) & (d[:, 0] > -.045)
                if c.clear(tool.grip[None], R[None], outline, cKDTree(q[~near]) if (~near).any() else None, .003) < 0:
                    log["reasons"]["no room at the handle"] = log["reasons"].get("no room at the handle", 0)+1
                    continue
                pre = tool.grip-.10*x
                up = tool.grip+over*UP
                hit = face-mark+tool.grip                   # hand when the face touches the block
                far = np.r_[hit[:2], max(up[2], hit[2]+HOVER)]
                X, Y = c.line(up, R, far, R)
                spots = [hit+dx*f+dy*g+h*UP for dx, dy in SHIFTS[:5] for h in (HOVER, -.006)]
                W = np.array([pre, tool.grip, up, *X, *spots])
                q_, good = c.solve(hand, W, np.repeat(R[None], len(W), 0), table)
                must = 3+len(X)+2
                if not good[:must].any(1).all():
                    log["reasons"]["out of reach"] = log["reasons"].get("out of reach", 0)+1
                    continue
                joint = c.path(q_[:must], good[:must], None, 1.6)
                if joint is None:
                    continue
                other = obs.arms["left" if hand == "right" else "right"].xyz
                if np.linalg.norm(W[:must]-other, axis=1).min() < .12:
                    log["reasons"]["other hand in the way"] = log["reasons"].get("other hand in the way", 0)+1
                    continue
                stops = _approach(hand, p0, R0, pre, R, table, tree, outline)
                if stops is None:
                    log["reasons"]["no free way to the hammer"] = log["reasons"].get("no free way to the hammer", 0)+1
                    continue
                cost = joint[0]+1.5*abs(lean)+.5*len(stops)-.3*good[must:].any(1).sum()+4*max(0., np.linalg.norm(hit[:2]-p0[:2])-.35)
                if best is None or cost < best["cost"]:
                    best = dict(cost=float(cost), hand=hand, R=R, pre=pre, stops=stops, up=up, way=X, hit=hit, f=f, g=g, lean=lean)
    need(best is not None, "no arm motion: "+(max(log["reasons"], key=log["reasons"].get) if log["reasons"] else "none"))
    log["choice"] = dict(hand=best["hand"], lean=best["lean"], cost=best["cost"])
    return best


def _approach(hand, p0, R0, pre, R, table, tree, outline):
    from face6 import approach
    return approach(hand, p0, R0, pre, R, table, tree, outline)


def attempt(env, obs, move, d, plans, planner, look, memory):
    d["seen"] = []
    p, live, tools, blocks = scene(obs, d["seen"], look > 0)
    if "block" in memory:
        blocks = blocks[:0] or [memory["block"]]            # it does not move
    tool, block = choose(env, obs, move, plans, planner, tools, blocks, memory)
    memory["block"] = block
    if look and tool.note["standing"] is False:
        d["lying"] = True
    if memory.get("shallow"):                                # the pads met nothing at half height: closer to the top
        tool.grip[2] = obs.table_z+max(.0135, tool.top-.75*tool.width)
    face = np.asarray(block.face, float)
    d.update(tool=tool.note, grip=tool.grip.tolist(), marks=[m.tolist() for m in tool.marks], face=face.tolist(), size=float(2*block.radius))
    arm = c.named_arm(obs.instruction)
    state = {h: move.state(h)[:2] for h in c.HANDS}
    b = plan(obs, p, live, tool, face, state, [arm] if arm else list(c.HANDS), d)
    hand, R, f, g = b["hand"], b["R"], b["f"], b["g"]
    wide = 1.
    for i, (x, r) in enumerate(b["stops"]):
        last = i+1 == len(b["stops"])
        move.go(hand, x, r, wide, "approach", tolerance=.006 if last else .02, allow=.03)
    move.go(hand, tool.grip, R, wide, "lower", tolerance=.004, allow=.012)
    width = move.go(hand, tool.grip, R, 0., "grasp", dwell=2)
    if move.done:
        return True
    d["grip_mm"] = 90*width

    def lost(why):
        memory["tool"], memory["lost"] = tool, move.state(hand)[0]
        x, r, _ = move.state(hand)
        move.go(hand, x+.02*UP, r, 1., "release", allow=.05)
        home, Rh = memory["home"][hand]
        try:
            move.go(hand, home, Rh, 1., "clear", tolerance=.02, tries=8, allow=9.)
        except PlanningError:
            pass
        raise Missed(why)
    if width < .025:
        memory["shallow"] = not memory.get("shallow", False)
        lost("nothing between the pads")
    # Lift and travel in short pieces: a slip then shows before the hand is far away.
    for i, x in enumerate([tool.grip+.03*UP, b["up"], *b["way"]]):
        width = move.go(hand, x, R, 0., "lift" if i < 2 else "transport", tolerance=.010, allow=.03)
        if move.done:
            return True
        if width < .025:
            lost("hammer slipped out")
    d["strikes"] = 0
    top = b["way"][-1][2]
    for mark in tool.marks:
        base = b["hit"]+(tool.marks[0]-mark)
        for dx, dy in SHIFTS:
            over = base+dx*f+dy*g
            if env.max_steps-env.steps < 12:
                break
            spots = np.array([over+HOVER*UP, over-.008*UP])
            if not c.solve(hand, spots, np.stack([R, R]), obs.table_z)[1].any(1).all():
                continue
            now, _, _ = move.state(hand)
            move.go(hand, np.r_[now[:2], max(now[2], over[2]+HOVER)], R, 0., "raise", tolerance=.010, allow=.05)
            width = move.go(hand, np.r_[over[:2], max(over[2]+HOVER, min(top, over[2]+HOVER))], R, 0., "hover", tolerance=.005, allow=.05)
            if move.done:
                return True
            if width < .025:
                lost("hammer slipped out")
            d["strikes"] += 1
            for h in (.010, .002, -.004, -.008):             # a tilted hammer touches earlier than planned
                width = move.go(hand, over+h*UP, R, 0., "strike", tolerance=.003, tries=2, allow=.05)
                if move.done:
                    return True
    # Back to where it lay, so that the next look sees it alone on the table.
    memory["shallow"] = False
    for x, phase in ((b["hit"]+HOVER*UP, "raise"), (np.r_[b["hit"][:2], top], "raise"), (b["up"], "return"), (tool.grip+.004*UP, "return")):
        move.go(hand, x, R, 0., phase, tolerance=.010, allow=.05)
        if move.done:
            return True
    lost("struck, no contact at the right place")


def rollout(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
    def run(move, detail, plans):
        detail["looks"] = []
        memory = dict(home={h: move.state(h)[:2] for h in c.HANDS})
        frame = obs
        for look in range(4):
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
        raise PlanningError(detail["looks"][-1].get("missed", "not struck"))
    import tools6
    return tools6.session(env, obs, "strike", run)
