"""Choose arm, wrist attitude and transit heights for a whole manipulation chain.

A chain is the ordered list of free-space and contact waypoints one hand has to
visit (approach, lower, grasp, lift, transport, place, release, retract). Every
candidate is checked at each waypoint and at the 0.15 m steps between waypoints
that the native action really requests. Candidates come back ranked, so a
controller can move on to the next one after a stall.

Inputs: observed geometry, instruction, proprioception and the public robot
description. No simulator state, task name, seed or episode id.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import re

import numpy as np

from .kin import HANDS, Robot, attitude

STEP = .145                         # native clamp is 0.15 m
LEANS = (0., .27, .54, .80, 1.05)   # 0, .27, .54 are the inclinations already in use
TIP = .0075                         # pad length beyond the pinch point (link7.STL)
OPEN = .045                         # finger travel in metres
MARGIN = .002                       # required gap between the arm's own spheres
FREE = frozenset(("clear", "approach", "lift", "transport", "retract", "behind", "basket approach"))


@dataclass(frozen=True)
class Way:
    phase: str
    xyz: np.ndarray
    opening: float = 1.
    turn: float = 0.                # yaw relative to the grasp yaw
    floor: float | None = None      # lowest height that still clears the scene

    def at(self, t):
        if self.floor is None or t <= 0 or self.floor >= self.xyz[2]:
            return self.xyz
        z = self.xyz[2]-t*(self.xyz[2]-self.floor)
        return np.r_[self.xyz[:2], z]


@dataclass
class Choice:
    hand: str
    yaw: float
    lean: float
    azimuth: float
    half: int                       # which of the two equivalent half-turn grasps
    drop: float                     # 0 keeps requested transit heights, 1 uses the floors
    late: float | None = None       # different inclination from transport onwards
    late_azimuth: float = 0.
    cost: float = 0.
    margin: float = 0.
    continuous: bool = False
    slack: float = np.inf           # clearance to observed points / the parked other arm
    plain: bool = False             # the original request, unchanged
    note: dict = field(default_factory=dict)

    def pose(self, way, home=None):
        lean, az = ((self.late, self.late_azimuth) if self.late is not None and way.phase in LATE
                    else (self.lean, self.azimuth))
        return way.at(self.drop), self.yaw+way.turn, lean, az

    def row(self):
        return dict(hand=self.hand, yaw=round(float(self.yaw), 4), lean=self.lean, azimuth=round(float(self.azimuth), 3),
                    half=self.half, drop=self.drop, late=self.late, cost=round(float(self.cost), 3),
                    margin_mm=round(1000*float(self.margin), 1), continuous=self.continuous, plain=self.plain)


LATE = frozenset(("transport", "place", "release", "retract"))


def words(text):
    return " ".join(re.findall(r"[a-z]+", text.lower()))


def allowed(text):
    """Hands the sentence permits. Two-hand or mixed sentences do not restrict the search."""
    names = set(re.findall(r"\b(left|right) (?:hand|arm|gripper)\b", words(text)))
    if len(names) == 1 and not re.search(r"\b(other|another|both|each|dual|opposite|two) (?:hand|arm)s?\b", words(text)):
        return tuple(names)
    return HANDS


def tips(rot, opening):
    """Lowest finger corners relative to the pinch point, world z, for (N,3,3) rotations."""
    half = OPEN*np.clip(opening, 0., 1.)+.010
    c = np.array([[TIP, s*half, w] for s in (-1, 1) for w in (-.011, .011)])
    return (rot @ c.T)[:, 2].min(1)


class Planner:
    def __init__(self, robot=None):
        self.robot = robot or Robot()
        self.home_R = {}
        for h, hand in self.robot.hands.items():
            _, M = hand.frames(np.zeros((1, 6)))
            self.home_R[h] = M[0, -1]
        self.solved = 0

    # -- single pose lists ------------------------------------------------
    def check(self, hand, tcp, rot):
        q, ok, gap = self.robot.hands[hand].ik(tcp, rot)
        self.solved += len(q)
        return q, ok & (gap > MARGIN), gap

    def half(self, hand, yaw, current=None):
        """Which half turn the adapter would pick from the current wrist orientation."""
        R = self.home_R[hand] if current is None else current
        return int(np.trace(attitude(yaw+np.pi).T @ R) > np.trace(attitude(yaw).T @ R))

    # -- candidates -------------------------------------------------------
    def candidates(self, ways, options, hands, prefer, yaws, current):
        """options maps hand -> ways, since a rim or wall grasp can depend on the hand."""
        out = []
        drops = (0., .5, 1.) if any(w.floor is not None for w in ways) else (0.,)
        for hand in hands:
            seq = options.get(hand)
            if seq is None:
                continue
            c = self.robot.hands[hand].home[:2]
            pick = next((w for w in seq if w.phase != "clear"), seq[-1]).xyz[:2]
            last = seq[-1].xyz[:2]
            base = [np.arctan2(*(p-c)[::-1]) for p in (pick, last, .5*(pick+last))]
            ring = [k*np.pi/4 for k in range(8)]
            base = [a for i, a in enumerate(base) if all(abs(np.angle(np.exp(1j*(a-b)))) > .15 for b in base[:i])]
            for yaw, extra in yaws[hand]:
                # The adapter takes the nearer half turn, so only that one can be executed.
                near = self.half(hand, yaw, current.get(hand))
                for lean in LEANS:
                    for i, az in enumerate((0.,) if not lean else (*base, *ring)):
                        for drop in drops:
                            cost = (.55*(hand != prefer)+extra+lean*.9+(lean > .54)*.5+(lean > .8)*.5
                                    + (.12 if lean and i >= len(base) else .0)+.10*drop)
                            out.append(Choice(hand, yaw, lean, az, near, drop, cost=cost,
                                              plain=not lean and not drop and hand == prefer and not extra))
        return sorted(out, key=lambda k: k.cost)

    def path(self, choice, ways, start=None):
        """Commanded poses including the native clamp. start=None skips the first leg."""
        p, xyz, yaw, lean, az, idx = start, [], [], [], [], []
        for i, w in enumerate(ways):
            goal, y, l, a = choice.pose(w)
            if p is None:
                pts = goal[None]
            else:
                n = max(1, int(np.ceil(np.linalg.norm(goal-p)/STEP-1e-9)))
                pts = p+(goal-p)*np.arange(1, n+1)[:, None]/n
            xyz.append(pts)
            for v, t in ((yaw, y+np.pi*choice.half), (lean, l), (az, a), (idx, i)):
                v += [t]*len(pts)
            p = goal
        return np.concatenate(xyz), attitude(np.array(yaw), np.array(lean), np.array(az)), np.array(idx)

    def verify(self, choice, ways, start=None, scene=None, table=None, other=None):
        """Full check. Returns None when feasible, otherwise the failing phase and reason."""
        xyz, rot, idx = self.path(choice, ways, start)
        q, ok, gap = self.check(choice.hand, xyz, rot)
        good = ok.any(1)
        if not good.all():
            return ways[idx[np.argmin(good)]].phase, "unreachable"
        choice.continuous = bool(ok.all(0).any())
        if choice.continuous:
            b = int(np.argmax(np.where(ok.all(0), np.where(ok, gap, 1).min(0), -1)))
            branch = np.full(len(q), b)
        else:
            branch = np.argmax(np.where(ok, gap, -1), 1)
        choice.margin = float(gap[np.arange(len(q)), branch].min())
        if table is not None:
            hit = self.touches(xyz, rot, np.array([ways[i].opening for i in idx]), table)
            if hit.any():
                return ways[idx[np.argmax(hit)]].phase, "finger would touch the table"
            hand = self.robot.hands[choice.hand]
            P, M = hand.frames(q[np.arange(len(q)), branch])
            use = np.array([i >= 4 and not l.endswith(("7", "8")) for i, l in zip(hand.ball_i, hand.links)])
            low = (hand.balls(P, M)[:, use, 2]-hand.ball_r[use]).min(1)
            if low.min() < table+.004:
                return ways[idx[np.argmin(low)]].phase, "wrist would touch the table"
        if scene is not None or other is not None:
            why = self.clear(choice, ways, xyz, rot, idx, q[np.arange(len(q)), branch], scene, other)
            if why:
                return why
        return None

    @staticmethod
    def touches(xyz, rot, opening, table):
        """Contact height is the caller's choice. Refuse only what the inclination adds."""
        drop = -np.array([tips(rot[k:k+1], opening[k])[0] for k in range(len(rot))])
        return (xyz[:, 2]-drop < table+.0005) & (drop-TIP > .0035)

    def passes(self, hand, ways, yaw, start, current=None, ramp=True, carried=(0., 0.)):
        """Would the unmodified controller get through? Returns the stalling phase or None.

        Mirrors the native action: 0.15 m clamp, nearest half turn, no motion when no
        pose exists, and (ramp=True) the reactive 0.27 rad inclination steps, which persist between chains.
        """
        R = self.home_R[hand] if current is None else current
        p, (lean, az) = np.array(start, float), carried
        for w in ways:
            while True:
                ok, p, R = self._reach(hand, p, R, w.xyz, yaw+w.turn, lean, az)
                if ok or np.linalg.norm(p-w.xyz) <= (.024 if ramp else .045):
                    break
                if not ramp or lean >= .52 or w.phase in ("grasp", "release", "press"):
                    return w.phase
                az = float(np.arctan2(*(w.xyz-self.robot.hands[hand].home)[[1, 0]]))
                lean += .27
        return None

    def _reach(self, hand, p, R, goal, yaw, lean, az):
        for _ in range(8):
            d = goal-p
            t = p+d*min(1., .15/max(1e-9, np.linalg.norm(d)))
            G = attitude(yaw+np.pi*self.half(hand, yaw, R), lean, az)
            if not self.check(hand, t, G)[1].any():
                return False, p, R
            p, R = t, G
            if np.linalg.norm(goal-p) < .004:
                return True, p, R
        return False, p, R

    def clear(self, choice, ways, xyz, rot, idx, q, scene, other):
        hand = self.robot.hands[choice.hand]
        P, M = hand.frames(q)
        balls = hand.balls(P, M)
        worst = np.inf
        if other is not None:
            d = np.linalg.norm(balls[:, :, None]-other[0][None, None], axis=3)-hand.ball_r[None, :, None]-other[1]
            d = d.min((1, 2))
            worst = min(worst, float(d.min()))
            if d.min() < .010:
                return ways[idx[np.argmin(d)]].phase, "too close to the other arm"
        if scene is not None and len(scene):
            # Wrist, hand and forearm against observed points. Fingers are allowed near
            # the pinch point, where the handled object itself is.
            use = hand.ball_i >= 4
            for k in range(len(xyz)):
                pts = scene[np.linalg.norm(scene-xyz[k], axis=1) > .075]
                if not len(pts):
                    continue
                d = np.linalg.norm(balls[k][use][:, None]-pts[None], axis=2)-hand.ball_r[use][:, None]
                worst = min(worst, float(d.min()))
                if d.min() < -.004:
                    return ways[idx[k]].phase, "observed obstacle"
        choice.slack = worst
        return None

    # -- entry --------------------------------------------------------------
    def rank(self, options, *, prefer, hands=HANDS, yaws=None, start=None, current=None, scene=None,
             table=None, parked=None, keep=4, budget=140, split=True, block=96):
        """Ranked feasible choices for one chain.

        options: {hand: [Way, ...]}; start: {hand: measured pinch xyz};
        parked: {hand: (centres, radii)} spheres of that hand while the other one works.
        Returns (choices, report).
        """
        start, current, parked = start or {}, current or {}, parked or {}
        yaws = yaws or {h: ((0., 0.),) for h in hands}
        first = options.get(prefer) or next(iter(options.values()))
        cands = self.candidates(first, options, hands, prefer, yaws, current)
        report = dict(candidates=len(cands), prefer=prefer)
        if table is not None:
            cands = self._dry(cands, options, table)
            report["above_table"] = len(cands)
        memo, heads, tails, why, chosen, tested = {}, [], [], {}, [], 0
        other = lambda c: parked.get(HANDS[1-HANDS.index(c.hand)])

        def confirm(pool):
            nonlocal tested
            for c in pool:
                if len(chosen) >= keep or tested >= budget:
                    return
                if any(self.alike(c, k) for k in chosen):
                    continue                    # a useful alternative differs from the ones before it
                tested += 1
                fail = self.verify(c, options[c.hand], start.get(c.hand), scene, table, other(c))
                if fail:
                    why[" / ".join(fail)] = why.get(" / ".join(fail), 0)+1
                else:
                    c.cost += .25*(not c.continuous)+20.*max(0., .008-c.margin)
                    chosen.append(c)

        # Cheapest candidates first, in blocks, and stop once enough chains are confirmed.
        for k in range(0, len(cands), block):
            part = cands[k:k+block]
            head, tail = self._ends(part, options, memo)
            heads += [c for c, v in zip(part, head) if v]
            tails += [c for c, v in zip(part, tail) if v]
            confirm([c for c, v, w in zip(part, head, tail) if v and w])
            if len(chosen) >= keep or tested >= budget:
                break
        if split and not chosen:
            confirm(self._split(heads, tails))
        chosen.sort(key=lambda c: (not c.plain, c.cost))
        report.update(checked=tested, ends=len(memo), refused=why, feasible=len(chosen))
        return chosen, report

    @staticmethod
    def alike(a, b):
        turn = abs(np.angle(np.exp(1j*(a.azimuth-b.azimuth)))) if a.lean and b.lean else 0.
        return (a.hand == b.hand and a.lean == b.lean and a.late == b.late and turn < .6
                and abs(a.yaw-b.yaw) < .25)

    def _dry(self, cands, options, table):
        rows, own = [], []
        for i, c in enumerate(cands):
            if c.lean:
                for w in options[c.hand]:
                    p, y, l, a = c.pose(w)
                    if p[2] < table+.07:
                        rows.append((*p, y+np.pi*c.half, l, a, w.opening))
                        own.append(i)
        if not rows:
            return cands
        v = np.array(rows)
        half = OPEN*np.clip(v[:, 6], 0., 1.)+.010
        c = np.stack([np.stack([np.full(len(v), TIP), s*half, np.full(len(v), t)], 1)
                      for s in (-1, 1) for t in (-.011, .011)], 1)
        drop = -np.einsum("nj,nkj->nk", attitude(*v[:, 3:6].T)[:, 2], c).min(1)
        bad = {own[i] for i in np.flatnonzero((v[:, 2]-drop < table+.0005) & (drop-TIP > .0035))}
        return [c for i, c in enumerate(cands) if i not in bad]

    def _ends(self, part, options, memo):
        """Reachability of the waypoint ends, before and after the load moves sideways."""
        head, tail = np.ones(len(part), bool), np.ones(len(part), bool)
        for hand in {c.hand for c in part}:
            ids = [i for i, c in enumerate(part) if c.hand == hand]
            seq = [w for w in options[hand] if w.phase not in ("grasp", "release")]
            # Far or high waypoints fail most often, so they are tested first.
            for w in sorted(seq, key=lambda w: -np.linalg.norm(w.xyz-self.robot.hands[hand].centre)):
                flag = tail if w.phase in LATE else head
                live = [i for i in ids if flag[i]]
                keys = []
                for i in live:
                    p, y, l, a = part[i].pose(w)
                    keys.append((hand, *np.round([*p, y+np.pi*part[i].half, l, a if l else 0.], 6)))
                new = [k for k in dict.fromkeys(keys) if k not in memo]
                if new:
                    v = np.array([k[1:] for k in new])
                    _, ok, _ = self.check(hand, v[:, :3], attitude(*v[:, 3:].T))
                    memo.update(zip(new, ok.any(1).tolist()))
                for i, k in zip(live, keys):
                    flag[i] = memo[k]
        return head, tail

    @staticmethod
    def _split(heads, tails, limit=60):
        """Grasp with one inclination and place with another. Costed above any constant one."""
        out, seen, by = [], set(), {}
        for b in tails:
            by.setdefault((b.hand, b.yaw, b.half, b.drop), []).append(b)
        for a in heads:
            for b in by.get((a.hand, a.yaw, a.half, a.drop), ()):
                k = (a.hand, a.yaw, a.half, a.drop, a.lean, a.azimuth, b.lean)
                if k not in seen:
                    seen.add(k)
                    out.append(replace(a, late=b.lean, late_azimuth=b.azimuth, plain=False,
                                       cost=a.cost+.5+.9*abs(a.lean-b.lean)))
        return sorted(out, key=lambda c: c.cost)[:limit]
