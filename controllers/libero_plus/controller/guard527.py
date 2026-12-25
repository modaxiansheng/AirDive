"""Opt-in, single-episode supplement to the frozen joint01 Plus dispatch."""
from contextlib import contextmanager
from dataclasses import dataclass
import re
from unittest.mock import patch

import numpy as np
from airdive.geometry import crop
from airdive.planner import PlanningError
from airdive_v3 import bowls
from scripts.plus_rules import project
import strategy


PHRASE = re.compile(
    r"(?:please )?(?:pick up|lift|grasp) the "
    r"(?:black bowl|dark(?:colored|hued)? (?:food )?container|dark bowl) "
    r"(?:(?P<center>from the (?:middle|center|centre) of the "
    r"(?:surface used for meals|table|tabletop))|"
    r"(?:resting atop|from atop|on top of|on) the "
    r"(?:container of baked sweets|cookie box|box of cookies)) "
    r"and (?:place it|set it down|put it) (?:on|onto) the "
    r"(?:flat dish|dish for eating|plate)"
)


def parse(text):
    match = PHRASE.fullmatch(" ".join(text.strip(" .").lower().split()))
    if match:
        return "center" if match["center"] else "cookie"


def require(ok, reason):
    if not ok:
        raise PlanningError("guard527: " + reason)


norm = np.linalg.norm


def detect(obs):
    """Union separate hypotheses from the same RGB-D, never acquire a second view."""
    c = obs.camera
    require(np.isfinite(obs.table_z) and np.isfinite(c.K).all() and np.isfinite(c.T).all()
            and abs(np.linalg.det(c.K)) > 1e-6, "invalid calibration")
    scene = bowls.locate(obs)
    alt = bowls.locate(project(obs))
    for key in ("bowl", "plate", "cookie", "ramekin"):
        for v in alt[key]:
            if all(norm(v - q) > .020 for q in scene[key]):
                scene[key].append(v)
        require(all(v.shape == (3,) and np.isfinite(v).all() for v in scene[key]),
                "invalid geometry")
    return scene


def select(role, scene, table):
    require(role in ("center", "cookie"), "unknown role")
    require(len(scene["plate"]) == 1, "plate ambiguity")
    dst, = scene["plate"]
    require(.002 < dst[2] - table < .025, "plate height")
    valid = []
    for p in scene["bowl"]:
        height = p[2] - table
        if role == "center":
            if abs(height - .050) <= .010 and height < .060 and norm(p[:2]) <= .16:
                valid.append(p)
        elif abs(height - .068) <= .008 and height >= .060:
            if not scene["cookie"] or any(norm(p[:2] - q[:2]) <= .055
                                          and .034 < p[2] - q[2] < .062
                                          for q in scene["cookie"]):
                valid.append(p)
    valid.sort(key=lambda v: norm(v[:2]))
    require(valid, "no matching bowl")
    if len(valid) > 1:
        require(role == "center" and norm(valid[1][:2]) - norm(valid[0][:2]) >= .035,
                "ambiguous bowl")
    src = valid[0]
    require(.11 < norm(src[:2] - dst[:2]) < .76, "source and plate spacing")
    require(all(norm(q[:2] - dst[:2]) > .105 for q in scene["bowl"] + scene["ramekin"]),
            "occupied plate")
    return src, dst


@dataclass
class Plan:
    source: np.ndarray
    plate: np.ndarray
    commands: list
    done = False

    def move(self, arm, xyz, opening, yaw, phase, **kwargs):
        self.commands.append((arm, xyz, opening, yaw, phase, kwargs))


def clear(obs, start, end):
    """Check sampled overhead approach corridor, excluding the initial wrist."""
    xyz, valid = crop(obs.camera, (0, 0, 1000, 1000))
    pts = xyz[valid]
    delta = end[:2] - start[:2]
    t = np.clip((pts[:, :2] - start[:2]) @ delta / max(1.e-8, delta @ delta), 0., 1.)
    dist = norm(pts[:, :2] - start[:2] - t[:, None] * delta, axis=1)
    along = start[2] + t * (end[2] - start[2])
    near = (dist < .050) & (norm(pts[:, :2] - start[:2], axis=1) > .090)
    require(np.count_nonzero(near & (pts[:, 2] > along - .055)) < 5, "blocked approach")


def plan(obs, role, budget, audit):
    scene = detect(obs)
    audit.update(geometry={k: [p.tolist() for p in scene[k]]
                           for k in ("bowl", "plate", "cookie", "ramekin")})
    src, dst = select(role, scene, obs.table_z)
    arm = obs.arms.get("right")
    require(arm is not None and np.isfinite(arm.xyz).all() and
            obs.table_z + .105 <= arm.xyz[2] < obs.table_z + .75, "initial arm pose")
    side = -1 if src[1] > 0 else 1
    if abs(src[1]) < .08 and abs(dst[1]) > .15 and dst[0] > src[0] - .10:
        side = -1 if dst[1] > 0 else 1
    if any(norm(v[:2] - src[:2] - [0., .086 * side]) < .065 for v in scene["ramekin"]):
        side *= -1
    far = src[0] - arm.xyz[0] > .30
    p = Plan(src, dst, [])
    bowls.transfer(p, src, dst, side=1 if far else side, yaw=np.pi / 2 if far else 0.)
    require(budget >= 160, "short budget")
    previous = arm.xyz
    for _, xyz, opening, yaw, phase, _ in p.commands:
        require(np.isfinite([*xyz, opening, yaw]).all() and norm(previous - xyz) <= .95
                and norm(xyz[:2]) <= .56 and .006 < xyz[2] - obs.table_z < .48, "workspace")
        previous = xyz
    finger = src[:2] + (p.commands[0][1][:2] - src[:2]) * (.086 / .046)
    require(all(norm(q[:2] - finger) > .065 for q in scene["ramekin"] + scene["bowl"]
                if q is not src), "finger clearance")
    clear(obs, arm.xyz, p.commands[0][1])
    audit.update(source=src.tolist(), plate=dst.tolist(), phases=[x[4] for x in p.commands])
    return p


def execute(servo, p, audit):
    """Consume once. Stop on uncertain feedback; never relaunch Q4 after a command."""
    audit["feedback"] = []
    offset = p.source - p.commands[1][1]
    for arm, xyz, opening, yaw, phase, kwargs in p.commands:
        env = servo.env
        if servo.done:
            return
        before = env.steps
        require(before < env.max_steps, "budget exhausted")
        servo.move(arm, xyz, opening, yaw, phase, **kwargs)
        require(before < env.steps <= env.max_steps, "step accounting")
        if servo.done:
            audit["terminal_phase"] = phase
            return
        state = env.proprio()[arm]
        err = float(norm(state.xyz - xyz))
        audit["feedback"].append(dict(phase=phase, error=err, width=float(state.opening)))
        require(err <= (.010 if phase in ("lower", "place", "grasp") else .018),
                phase + " residual")
        require(0 <= state.opening <= 1, "invalid gripper")
        if phase in ("approach", "lower", "release"):
            require(state.opening >= .60, phase + " opening")
        if phase in ("lift", "clear", "transport", "place"):
            require(.025 < state.opening < .85, phase + " grip")
            now = detect(env.observe())
            expected = state.xyz + offset
            matches = [v for v in now["bowl"] if norm(v - expected) <= .030]
            require(len(matches) == 1, phase + " bowl follow")
            require(len(now["plate"]) == 1 and norm(now["plate"][0] - p.plate) < .025,
                    phase + " plate changed or occluded")


@contextmanager
def installed(audit):
    """Install around exactly one serial bench.evaluate in a dedicated worker."""
    raw = strategy.dispatch
    first = True

    def dispatch(obs, servo, route, events, pots=None):
        nonlocal first
        initial, first = first, False
        unused = initial and not route and not servo.log and servo.env.steps == 0
        answer = raw(obs, servo, route, events, pots)
        if (not unused or answer != (None, "no applicable skill") or servo.done or servo.log
                or servo.env.steps or route != strategy.base.evaluate.ranked(None)
                or servo.env.variant != "plus" or not servo.env._wrapped_images):
            return answer
        role = parse(obs.instruction)
        if role is None:
            return answer
        item = {"role": role, "issued": False}
        audit.append(item)
        try:
            p = plan(obs, role, servo.env.max_steps, item)
        except PlanningError as exc:
            item["decline"] = str(exc)
            return answer
        item["issued"] = True
        try:
            execute(servo, p, item)
        except PlanningError as exc:
            item["stop"] = str(exc)
            raise
        return "support bowl", None

    with patch.object(strategy, "dispatch", dispatch):
        yield
