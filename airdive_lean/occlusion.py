"""Recover objects after occlusion with calibrated RGB-D and measured grasp feedback.

Simulation only. A semantic planner proposes a colour sequence from the live view.
No layout identifiers, task file, reward or simulator object poses are policy inputs.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict

from .regions import Decline, cover_roles, reobserve, require


def request(instruction, colors):
    """Use the same protocol for both planners, without supplying the spatial answer."""
    keys = ("cover", "uncover")
    seq = dict(type="array", minItems=len(colors), maxItems=len(colors),
               items={"type": "string", "enum": sorted(colors)})
    schema = dict(type="object", properties={k: seq for k in keys}, required=list(keys),
                  additionalProperties=False)
    prompt = ("Plan a simulated tabletop manipulation. Use only the image and task, no tools. "
              "Return JSON. 'cover' lists the colors of the small blocks in the order they "
              "must be covered. Determine the colors from the image, ignoring the larger "
              "inverted cups. 'uncover' lists the colors in the order that the task requests "
              "them to be revealed. Use every block once per list. Task: " + instruction)
    return prompt, schema


def schedule(memory, plan):
    """Constrain the model to the observed bijection and the actual instruction."""
    require(type(plan) is dict and set(plan) == {"cover", "uncover"}, "invalid plan")
    order = [p.block.color for p in memory.pairs]
    require(len(order) == len(set(order)) and len(order) >= 2, "ambiguous objects")
    require(re.search(r"\bleft to right\b", memory.text), "unknown spatial instruction")
    require(plan["cover"] == order, "model and measured colour order disagree")
    require(plan["uncover"] == list(memory.uncover), "model and reveal order disagree")
    require(sorted(order) == sorted(memory.uncover), "not a permutation")
    return [(phase, color) for phase in ("cover", "uncover") for color in plan[phase]]


def pose(arm, xy, z, grip, path="line"):
    xyz = [float(v) for v in (*xy, z)]
    require(all(map(math.isfinite, xyz)), "invalid target")
    return dict(op="move_pose", arm=arm, xyz=xyz, pitch=90, yaw=0, gripper=grip, path=path)


def transport(src, dst, table, opening, record, approach="auto"):
    """Yield bounded Lean commands and process each returned measurement before continuing."""
    arm = "left" if src.xy[0]+dst[0] < 0 else "right"
    require(src.body_width is not None and .025 < src.body_width < .085 and
            .035 < src.z < .115 and .035 < math.dist(src.xy, dst) < .24,
            "out of grasp envelope")
    z = float(table + .53 * src.z)
    clearance = float(table + src.z + .040)
    require(clearance > z + .045, "insufficient lift")
    # The first transit and the return are clear of the work surface.
    yield pose(arm, src.xy, clearance, -1, approach)
    yield pose(arm, src.xy, z, -1)
    contact = yield dict(op="grip", arm=arm, gripper=1)
    width = contact.get("width_m")
    record("contact", arm=arm, width=width, expected=src.body_width)
    if (not contact.get("holding") or width is None or
            not .68 * src.body_width <= width <= 1.32 * src.body_width):
        yield dict(op="grip", arm=arm, gripper=-1)
        yield pose(arm, src.xy, clearance, -1)
        yield dict(op="home", arm=arm)
        return False
    before = opening(arm)
    yield pose(arm, src.xy, clearance, 1)
    after = opening(arm)
    record("lift", opening_before=before, opening_after=after)
    require(before > .01 and .70 * before <= after <= 1.30 * before, "lost at lift")
    yield pose(arm, dst, clearance, 1)
    require(.70 * before <= opening(arm) <= 1.30 * before, "lost in transit")
    yield pose(arm, dst, z + .0025, 1)
    yield dict(op="grip", arm=arm, gripper=-1)
    yield pose(arm, dst, clearance, -1)
    yield dict(op="home", arm=arm)
    return True


class OcclusionPolicy:
    """A single-episode coroutine for Session.run. The model cannot issue joint commands."""

    def __init__(self, observe, planner, record, *, approach="auto"):
        self.observe, self.planner, self.record = observe, planner, record
        require(approach in ("auto", "joint"), "invalid pregrasp path")
        self.approach = approach
        self.verified = 0
        self.reason = None
        self._program = self._steps()
        self._last = None

    def _steps(self):
        initial = self.observe()
        memory = cover_roles(initial)
        self.record("memory", **asdict(memory))
        prompt, schema = request(initial.instruction, memory.uncover)
        if self.planner is None:
            plan = dict(cover=[p.block.color for p in memory.pairs], uncover=list(memory.uncover))
            self.record("geometry_only", approach=self.approach)
        else:
            plan = self.planner(initial.camera.rgb, prompt, schema)
        self.record("plan", **plan)
        stages = schedule(memory, plan)
        index = {p.block.color: p for p in memory.pairs}
        expected = {c: "initial" for c in index}
        for phase, color in stages:
            for attempt in range(2):
                current = self.observe()
                seen = reobserve(current, memory)
                require(all(seen[c]["position"] == state for c, state in expected.items()),
                        "configuration changed")
                pair = index[color]
                xy = pair.block.xy if phase == "cover" else pair.cup.xy
                src = seen[color]["cup"]
                self.record("stage", phase=phase, color=color, source=src.xy, target=xy,
                            attempt=attempt)
                moved = yield from transport(src, xy, current.table_z,
                                             lambda a: self.observe().arms[a].opening,
                                             self.record, self.approach)
                if moved:
                    break
            require(moved, "no confirmed contact after fresh observation")
            expected[color] = "over_block" if phase == "cover" else "initial"
            fresh = reobserve(self.observe(), memory)
            require(all(fresh[c]["position"] == state for c, state in expected.items()),
                    "placement not verified")
            self.verified += 1
            self.record("verified", phase=phase, color=color, count=self.verified)

    def __call__(self, view):
        result = view["last"]
        try:
            if self._last:
                self.record("response", command=self._last, result=result)
                require(result is not None and "error" not in result, "tool rejected command")
                if self._last["op"] in ("move_pose", "home"):
                    require(result.get("reached") and not result.get("blocked"), "path incomplete")
            self._last = self._program.send(result)
            return self._last
        except (StopIteration, Decline) as end:
            self.reason = str(end) if isinstance(end, Decline) else "sequence complete"
            self.record("stop", reason=self.reason)
            return {"op": "stop"}
