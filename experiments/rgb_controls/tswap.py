"""Three transfers using live RGB-D footprints, measured gripper feedback and Lean."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import re

import cv2
import numpy as np

from airdive_lean.regions import Decline, require, view


def wrap(deg):
    return (float(deg) + 180.) % 360. - 180.


def axes(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


@dataclass(frozen=True)
class Piece:
    center: tuple
    yaw: float            # directed crossbar axis, stem to cap is yaw + 90
    size: tuple           # crossbar extent, total height in the table plane
    stem: float           # estimated stem width
    cap: float            # thickness of the transverse bar
    z: float              # above observed table
    rgb: tuple
    fit: float

    def grasp(self, slot):
        # Offset along the stem in the slot's frame. The bounding box center is
        # often too close to the bar for the fingers to pass beside the stem.
        offset = -.5 * self.cap
        return tuple(map(float, np.array(slot.center) + axes(slot.yaw)[:, 1] * offset))


def fit_piece(xy, rgb, z):
    """Fit one directed T. A mere rectangular or isotropic patch is insufficient."""
    theta = cv2.minAreaRect(xy.astype(np.float32))[2]
    fits = []
    for yaw in (wrap(theta + k) for k in (0, 90, 180, 270)):
        basis = axes(yaw)
        uv = xy @ basis
        lo, hi = np.quantile(uv, [.005, .995], axis=0)
        span = hi-lo
        if not (.038 < min(span) and max(span) < .175):
            continue
        x, y = ((uv-lo)/span).T
        edge = (x < .16) | (x > .84)
        bottom = y < .33
        if min(edge.sum(), bottom.sum()) < 5:
            continue
        # Use both observed edges. Doubling a radius around the box centre
        # overestimates the width if one edge is displaced by a pixel.
        lo_stem, hi_stem = np.quantile(x[bottom], [.01, .99])
        stem = float(hi_stem - lo_stem)
        cap = float(np.quantile(1.-y[edge], .96))
        if not (.11 <= stem <= .64 and .105 <= cap <= .59):
            continue
        w, thick = stem*span[0], cap*span[1]
        if not (.009 < w < .074 and span[1]-thick > .024):
            continue
        # Both wings, central stem, and the junction must all have support.
        if min(np.sum(x < .15), np.sum(x > .85), np.sum(y < .18),
               np.sum((y > 1-cap) & (np.abs(x-.5) < .1))) < 3:
            continue
        outside = (np.abs(x-.5) > .5*stem+.055) & (y < 1-cap-.055)
        frac = float(np.mean(outside))
        expected = cap / (cap + stem*(1-cap))
        err = frac + .4 * abs(float(np.mean(y >= 1-cap)) - expected)
        if err > .135:
            continue
        fits.append(Piece(tuple(map(float, basis @ ((hi+lo)*.5))), yaw,
                          tuple(map(float, span)), float(w), float(thick), float(z),
                          tuple(map(int, np.median(rgb, axis=0))), 1.-err))
    return fits[0] if len(fits) == 1 else None


def sense(obs):
    x, y, z, fg, rgb = view(obs)
    mask = fg & (z > .008) & (z < .095)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    pieces = []
    for i in range(1, n):
        a, b, w, h, count = map(int, stats[i])
        if count < 65 or min(a, b, labels.shape[1]-a-w, labels.shape[0]-b-h) < 2:
            continue
        jj, ii = np.nonzero(labels[b:b+h, a:a+w] == i)
        jj, ii = jj+b, ii+a
        depth = z[jj, ii]
        top = float(np.quantile(depth, .92))
        near = np.abs(depth-top) < .003
        if top < .013 or near.sum() < max(55, count*.27):
            continue
        jj, ii = jj[near], ii[near]
        piece = fit_piece(np.stack([x[jj, ii], y[jj, ii]], axis=1), rgb[jj, ii], top)
        if piece is not None:
            pieces.append(piece)
    require(len(pieces) == 2, "need two separate, directed T surfaces")
    pieces.sort(key=lambda p: p.center)
    a, b = pieces
    require(max(abs(u-v) for u, v in zip((*a.size, a.stem, a.z), (*b.size, b.stem, b.z))) < .012,
            "shape mismatch")
    return pieces, (x, y, z)


def buffer_slot(pair, cloud):
    """Find a visible free disk with measured table support around the pair."""
    x, y, z = cloud
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    mid = np.mean([p.center for p in pair], axis=0)
    radius = max(math.hypot(*p.size) for p in pair)/2. + .016
    # Quantize confirmed table samples in a small XY grid, without using task geometry.
    size = radius/6.
    wx, wy = ((x[valid]-mid[0])/size), ((y[valid]-mid[1])/size)
    wz = z[valid]
    keep = (np.abs(wx) < 45) & (np.abs(wy) < 45)
    ix, iy = np.rint(wx[keep]).astype(int)+45, np.rint(wy[keep]).astype(int)+45
    support = np.zeros((91, 91), bool)
    clear = np.abs(wz[keep]) < .003
    support[iy[clear], ix[clear]] = True
    support[iy[~clear], ix[~clear]] = False
    yy, xx = np.ogrid[-6:7, -6:7]
    disk = xx*xx+yy*yy <= 36
    for dist in (1.7*radius, 2.1*radius, 2.5*radius, 3.*radius):
        for deg in (-90, -65, -115, -40, -140, 90, 65, 115):
            dx, dy = np.rint(axes(deg)[:, 0] * dist/size).astype(int)
            xy = mid + np.array([dx, dy])*size
            patch = support[39+dy:52+dy, 39+dx:52+dx]
            if (patch[disk].all() and min(math.dist(xy, p.center) for p in pair) >= 2*radius
                    and max(math.dist(xy, p.center) for p in pair) <= .29):
                # Orient the parked piece for its eventual destination. This keeps
                # the final reach from requiring a large turn after regrasp.
                return replace(pair[0], center=tuple(map(float, xy)), yaw=pair[1].yaw)
    raise Decline("no observed free buffer")


def plan(obs):
    text = obs.instruction.lower()
    require(re.search(r"\b(swap|exchange)\b", text) and re.search(r"\bt[- ]shaped\b", text)
            and "orientation" in text and "do not" not in text, "unsupported instruction")
    pair, cloud = sense(obs)
    a, b = pair
    tmp = buffer_slot(pair, cloud)
    return a, b, tmp


def verify(pair, expected):
    """Require the moved piece in its intended directed slot and the other unchanged."""
    for identity, slot in expected:
        hits = [p for p in pair if math.dist(p.center, slot.center) <= .014
                and abs(wrap(p.yaw-slot.yaw)) <= 12
                and math.dist(identity.rgb, p.rgb) <= 78]
        require(len(hits) == 1, "placement, colour or orientation not verified")


def pose(arm, xy, z, yaw, grip, path="line"):
    return dict(op="move_pose", arm=arm, xyz=[*xy, float(z)], pitch=90.,
                yaw=wrap(yaw), gripper=grip, path=path)


class GraspRejected(Decline):
    """Contact could not be confirmed at the source. The hand has retracted."""


def _source_patch(obs, center, width, top, rise):
    """Look for a flat top still at its original height or rising with the hand.

    The wrist can obscure the source. Missing pixels never confirm a lift.
    Ignore the generic near-gripper exclusion since the grasp itself is in view.
    """
    u, v, z, _, _ = view(obs)
    inside = (u-center[0])**2 + (v-center[1])**2 <= (.49*width)**2
    def count(height):
        return int(np.count_nonzero(inside & (np.abs(z-height) < .0027)))
    old = count(top)
    moved = count(top+rise)
    visible = int(inside.sum())
    label = "occluded"
    if old >= max(16, .21*visible):
        label = "still_on_support"
    elif moved >= max(16, .21*visible):
        label = "raised_surface"
    return dict(label=label, original_px=old, raised_px=moved, pixels=visible)


def _zero_motion(cmd, reply):
    """A refused straight path, distinct from an incomplete physical action."""
    return (cmd.get("op") == "move_pose" and cmd.get("path") == "line"
            and cmd.get("gripper") == 1 and cmd.get("arm") == reply.get("arm")
            and reply.get("steps_used") == 0 and reply.get("reached") is False
            and reply.get("blocked") is False and reply.get("truncated") is False
            and not reply.get("note") and reply.get("path") is None
            and reply.get("start_xyz") == reply.get("final_xyz")
            and re.fullmatch(r"the line leaves the arm's reach [0-9.]+ m along it "
                             r"\(the target itself is reachable: path='auto' swings\)",
                             reply.get("ik_error") or "") is not None)


def _repark(piece, dst, cmd, reply, before, after, hand, baseline, low):
    """Relax only the temporary yaw within the same measured free disk."""
    from pyrualean.hosts import robodojo_kinematics as kin

    arm = cmd["arm"]
    require(_zero_motion(cmd, reply) and before.get("remaining_steps") == after.get("remaining_steps")
            and after.get("remaining_steps", 0) >= 150 and after.get("remaining_calls", 0) >= 24,
            "unverified zero-motion refusal or insufficient budget")
    first = before.get("state", {}).get(arm, {})
    last = after.get("state", {}).get(arm, {})
    q = last.get("joints", ())
    require(len(q) == 6 and len(first.get("joints", ())) == 6
            and np.allclose(q, first["joints"], atol=1e-6, rtol=0.)
            and math.dist(reply["start_xyz"], hand.xyz) < .002
            and math.dist(reply["target_xyz"], cmd["xyz"]) < .0002
            and .85*baseline <= hand.opening <= 1.15*baseline
            and abs(last.get("gripper",-1)-hand.opening) < .01
            and abs(first.get("gripper",-1)-hand.opening) < .01,
            "unverified stationary loaded arm")
    high = cmd["xyz"][2]
    require(high-low >= .045 and abs(hand.xyz[2]-high) < .007
            and math.dist(hand.xyz[:2],piece.grasp(piece)) < .006, "unsafe transfer height")
    turn = wrap(dst.yaw-piece.yaw)
    # Both the lift-height line and the vertical descent must be feasible
    # without a joint-space swing. Recompute the TCP offset for every angle.
    for reduction in (8., 16., 28., 42.):
        if abs(turn) < reduction:
            break
        delta = -math.copysign(reduction,turn)
        slot = replace(dst,yaw=wrap(dst.yaw+delta))
        xy, yaw = piece.grasp(slot), wrap(cmd["yaw"]+delta)
        t = np.eye(4)
        t[:3,:3] = kin.orientation(90.,yaw,0.)
        t[:3,3] = [*xy,high]
        route, reason = kin.line_path(arm,q,t)
        if reason or not route:
            continue
        t[2,3] = low+.002
        descent, reason = kin.line_path(arm,route[-1],t)
        if not reason and descent:
            return slot, xy, yaw
    raise Decline("no straight route to the temporary support")


class SwapPolicy:
    """One-shot coroutine for airdive_lean.session.Session.run(decide)."""
    def __init__(self, observe, record=lambda *a, **k: None):
        self.observe = observe
        self.record = record
        self.count = 0
        self.reason = None
        self.previous = None
        self.contact_motion = False
        self._parking = False
        self._view = {}
        self.program = self._steps()

    @property
    def verified(self):
        return self.count

    def _probe(self, piece, arm, xy, yaw, low):
        """Test a wide contact above the source before committing to transport."""
        start = self.observe().arms[arm]
        anchor = float(start.xyz[2])
        first = previous = float(start.opening)
        require(.01 < first < .9 and abs(anchor-low) < .009, "unreliable probe start")
        for dz in (.010, .020):
            yield pose(arm, xy, low+dz, yaw, 1)
            obs = self.observe()
            hand = obs.arms[arm]
            rise = float(hand.xyz[2])-anchor
            gap = float(hand.opening)
            drift = math.dist(hand.xyz[:2], xy)
            require(math.isfinite(gap) and math.isfinite(rise) and math.isfinite(drift),
                    "invalid lift feedback")
            stable = (.70*first <= gap <= 1.22*first and .77*previous <= gap <= 1.18*previous
                      and drift <= .008 and abs(rise-dz) <= .007)
            patch = _source_patch(obs, xy, piece.stem, piece.z, rise) if dz == .020 else {}
            self.record("lift_probe", arm=arm, rise=rise, opening=gap, initial=first,
                        drift=drift, stable=stable, **patch)
            if not stable or patch.get("label") == "still_on_support":
                # Keep the hand over the original supported footprint. Never
                # translate after a conflicting image or a collapsing opening.
                if gap >= .7*first and drift <= .008:
                    yield pose(arm, xy, low+.003, yaw, 1)
                return False
            previous = gap
        return True

    def _transfer(self, piece, dst, table, *, clearance=.055, arm=None, grasp_fraction=.55, parking=False):
        src_xy, dst_xy = piece.grasp(piece), piece.grasp(dst)
        arm = arm or ("left" if src_xy[0]+dst_xy[0] < 0 else "right")
        # At pitch 90 the jaws close along yaw. Do not treat yaw+180 as equivalent
        # after contact, even if the empty fingers arrived flipped by the IK solver.
        high = table+piece.z+clearance
        require(.45 <= grasp_fraction <= .75, "unsafe grasp height")
        low = table+max(.0155, grasp_fraction*piece.z)
        yield pose(arm, src_xy, high, piece.yaw, -1, "auto")
        down = yield pose(arm, src_xy, low, piece.yaw, -1)
        yaw = down["yaw"]
        final_yaw = wrap(yaw + wrap(dst.yaw-piece.yaw))
        close = yield dict(op="grip", arm=arm, gripper=1)
        width = close.get("width_m")
        self.record("contact", arm=arm, expected=piece.stem, measured=width)
        plausible = bool(close.get("holding") and width and .65*piece.stem <= width <= 1.4*piece.stem)
        # A broad contact can be an oblique grasp or a collision. Test it
        # in place with two measured lifts. A width alone never clears it.
        if close.get("holding") and width and 1.4*piece.stem < width <= 1.8*piece.stem:
            plausible = yield from self._probe(piece, arm, src_xy, yaw, low)
        if not plausible:
            empty = yield dict(op="grip", arm=arm, gripper=-1)
            require(empty.get("opening", 0.) > .88, "release blocked")
            yield pose(arm, src_xy, high, yaw, -1)
            yield dict(op="home", arm=arm)
            raise GraspRejected("unconfirmed grasp")
        baseline = self.observe().arms[arm].opening
        require(baseline > .01, "closed on air")
        def check_hold():
            require(.7*baseline <= self.observe().arms[arm].opening <= 1.3*baseline,
                    "opening changed in transit")

        yield pose(arm, src_xy, high, yaw, 1)
        check_hold()
        self._parking = parking
        before = self._view
        cmd = pose(arm, dst_xy, high, final_yaw, 1)
        reply = yield cmd
        self._parking = False
        if parking and _zero_motion(cmd, reply):
            dst, dst_xy, final_yaw = _repark(piece, dst, cmd, reply, before, self._view,
                                             self.observe().arms[arm], baseline, low)
            self.record("repark", arm=arm, prior_yaw=cmd["yaw"], yaw=final_yaw,
                        center=dst.center, offset_target=dst_xy)
            yield pose(arm, dst_xy, high, final_yaw, 1)
        check_hold()
        yield pose(arm, dst_xy, low+.002, final_yaw, 1)
        check_hold()
        opened = yield dict(op="grip", arm=arm, gripper=-1)
        require(opened.get("opening", 0.) > .88, "release blocked")
        yield pose(arm, dst_xy, high, final_yaw, -1)
        yield dict(op="home", arm=arm)
        return dst

    def _steps(self):
        initial = self.observe()
        a, b, tmp = plan(initial)
        self.record("poses", first=asdict(a), second=asdict(b), buffer=asdict(tmp))
        # Save both target poses at the start. Re-sense the grasp after every move.
        current = [a, b]
        for i in range(3):
            source, dst = ((a,tmp), (b,a), (tmp,b))[i]
            piece = min(current, key=lambda p: math.dist(p.center, source.center))
            require(math.dist(piece.center, source.center) < .014, "source lost")
            actual = yield from self._transfer(piece, dst, initial.table_z, parking=(i==0))
            if i == 0:
                tmp = actual
            expected = ([(a,tmp),(b,b)], [(a,tmp),(b,a)], [(b,a),(a,b)])[i]
            current, _ = sense(self.observe())
            verify(current, expected)
            self.count += 1
            self.record("verified", transfers=self.count)

    def __call__(self, view):
        if self.reason is not None:
            return {"op": "stop"}
        self._view = view
        response = view["last"]
        try:
            if self.previous:
                self.record("response", command=self.previous, response=response)
                require(response and "error" not in response, "tool refused")
                if self.previous["op"] in ("move_pose", "home") and not self.contact_motion:
                    require((response.get("reached") and not response.get("blocked"))
                            or (self._parking and _zero_motion(self.previous, response)),
                            "path incomplete")
                    require("closest one" not in (response.get("note") or ""), "approximate IK")
            self.previous = self.program.send(response)
            return self.previous
        except (StopIteration, Decline) as exc:
            self.reason = str(exc) if isinstance(exc, Decline) else "three placements observed"
            self.record("stop", reason=self.reason)
            return {"op": "stop"}
