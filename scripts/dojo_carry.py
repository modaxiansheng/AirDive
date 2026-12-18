"""Bounded, phase-aware wrist control for the RoboDojo X5 transfer servo."""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from itertools import islice
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from airdive.adapters import robodojo
from scripts import dojo_feedback, dojo_transfer


MODES = ("nominal-first", "hold-near")
PHASES = frozenset(("transport", "place", "release", "handoff", "retract", "clear"))


def _tilts(rot, tip, start, base, target):
    ray = target.xyz[:2] - np.asarray(base[:2])
    radius = float(np.linalg.norm(ray))
    if radius < .001:
        return
    axis = np.array([ray[1], -ray[0], 0.]) / radius
    down = Rotation.from_euler("y", np.pi / 2)
    refs = [Rotation.from_euler("z", target.yaw + a) * down for a in (0., np.pi)]
    previous = min((rot * ref.inv()).magnitude() for ref in refs)
    # Each query starts at the same measured pose. Never accumulate trial moves.
    for extra, limit in ((.14, .018), (.18, .012), (.18, .006), (.18, .002)):
        angle = min(.83, previous + extra)
        tilt = Rotation.from_rotvec(axis * angle)
        diff = min((tilt * ref * rot.inv() for ref in refs), key=lambda r: r.magnitude())
        orient = Rotation.from_rotvec(robodojo._bounded(diff.as_rotvec(), .18)) * rot
        centre = start + robodojo._bounded(target.xyz - start, limit)
        goal = np.r_[centre - orient.apply(tip), orient.as_quat()[[3, 0, 1, 2]]]
        yield goal, dict(step_limit_m=limit, target_tilt=angle,
                         turn_rad=(orient * rot.inv()).magnitude(),
                         shift_m=float(np.linalg.norm(centre - start)), centre=centre.tolist())


def candidates(pose, bias, base, target, *, phase, mode="nominal-first"):
    """Yield up to five (link pose, diagnostics) pairs for one native action."""
    if mode not in MODES:
        raise ValueError("Unknown carry mode")
    nominal = robodojo._link_goal(pose, bias, target)
    if phase not in PHASES:
        yield nominal, {}
        return
    pos, rot = robodojo._link(pose)
    tip = np.array([float(bias), 0., 0.])
    start = pos + rot.apply(tip)
    delta = np.asarray(target.xyz) - start
    if (bias <= 0 or np.shape(base[:2]) != (2,)
            or not np.isfinite([*start, *delta, *base[:2], target.yaw]).all()):
        raise ValueError("Invalid X5 carry geometry")
    tilts = _tilts(rot, tip, start, base, target)
    if phase == "transport" and (mode == "nominal-first" or np.linalg.norm(delta) > .009):
        yield nominal, {}
        yield from tilts
        return
    # Preserve the observed attitude while translating the pinch point.
    shift = robodojo._bounded(delta, .018)
    held = np.r_[pos + shift, rot.as_quat()[[3, 0, 1, 2]]]
    info = dict(turn_rad=0., step_limit_m=.018, centre=(start + shift).tolist(),
                shift_m=float(np.linalg.norm(shift)))
    if phase == "clear":
        yield nominal, {}
        yield held, info
    else:
        yield held, info
        yield nominal, {}
    yield from islice(tilts, 3)


class CarryReach(robodojo.RoboDojo):
    """Use the standard camera, joint limits, step budget, home and scoring."""

    def __init__(self, *args, carry_mode="nominal-first", **kwargs):
        if carry_mode not in MODES:
            raise ValueError("Unknown carry mode")
        super().__init__(*args, **kwargs)
        self.carry_mode = carry_mode
        self.phase = None
        self.carry_ik = []

    def reset(self):
        self.phase = None
        self.carry_ik = []
        return super().reset()

    @contextmanager
    def carry_phase(self, phase):
        previous, self.phase = self.phase, phase
        try:
            yield
        finally:
            self.phase = previous

    def step(self, target, *, phase=None):
        """A caller can pass the phase directly or scope it to one servo move."""
        phase = self.phase if phase is None else phase
        entry = dict(sequence=self.steps + 1, phase=phase, arm=target.arm,
                     eligible=phase in PHASES, candidates=[])
        if entry["eligible"]:
            ended = self._carry_step(target, entry)
        else:
            ended = super().step(target)
        self.carry_ik.append(entry)
        return ended

    def _carry_step(self, target, entry):
        env = self._env
        if self._result is not None or env.end_flag[0] or self.steps >= self.max_steps:
            raise RuntimeError("RoboDojo episode has ended")
        if (target.arm not in self._robots or np.shape(target.xyz) != (3,)
                or not np.isfinite([*target.xyz, target.opening, target.yaw]).all()
                or not 0 <= target.opening <= 1):
            raise ValueError("Invalid X5 target")
        manager, robot = env.robot_manager, self._robots[target.arm]
        pose = np.array(manager.get_real_endpose(robot)[0], dtype=float, copy=True)
        bias = float(robot.gripper_bias)
        base = np.array(robot.default_root_pos, dtype=float, copy=True).reshape(-1)
        entry.update(pose=pose.tolist(), bias=bias, base=base.tolist())
        proposals = candidates(pose, bias, base, target, phase=entry["phase"], mode=self.carry_mode)
        goals = {}
        for index, (goal, info) in enumerate(proposals):
            if goal.shape != (7,) or not np.isfinite(goal).all():
                raise ValueError("Invalid X5 wrist proposal")
            ik = manager.solve_ik(target_pose=goal, env_idx=0, robot=robot)
            ok = ik["status"] == "Success"
            entry["candidates"].append(dict(i=index, ok=ok, goal=goal.tolist(), **info))
            if ok:
                q = np.asarray(ik["joint_value"])
                if q.shape != (6,) or not np.isfinite(q).all():
                    raise ValueError("Invalid solution from X5 IK")
                goals[target.arm] = q
                break
        if not goals:
            self._ik_misses += 1
        self._grips[target.arm] = float(target.opening)
        # All misses still consume one real command at the current arm joints.
        return self._advance(self._joints(), goals)


class CarryServo(dojo_transfer.TransferServo):
    def move(self, arm, xyz, opening, yaw, phase, **kwargs):
        with self.env.carry_phase(phase):
            return super().move(arm, xyz, opening, yaw, phase, **kwargs)


def _identity(mode):
    # TransferServo supplies its own fingerprint when the evaluator is active.
    fingerprint = sha256(bytes.fromhex(dojo_feedback.controller_hash())
                         + Path(__file__).read_bytes() + mode.encode()).hexdigest()
    return {"carry_mode": mode, "controller_sha": fingerprint}


def _bind_output(folder, jobs, identity):
    """Check completed and interrupted trials before the generic UID skip."""
    marker = folder / "carry.manifest"
    for job in jobs:
        path = folder / (dojo_feedback.motion_eval.run.digest(job) + ".json")
        if path.exists():
            row = json.loads(path.read_bytes())
            if row.get("job") != job or any(row.get(k) != v for k, v in identity.items()):
                raise ValueError("Incompatible carry record. Use a separate output directory.")
    try:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(identity, stream, sort_keys=True)
            stream.write("\n")
    except FileExistsError:
        if json.loads(marker.read_bytes()) != identity:
            raise ValueError("Different carry mode or controller. Use a separate output directory.")


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--carry-mode", choices=MODES, default=MODES[0],
                        help="Wrist proposal order during transport (default %(default)s)")
    options, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    evaluator = dojo_feedback.dojo_eval
    run = dojo_feedback.motion_eval.run
    measured, write = dojo_feedback.measured, run.write
    mode = options.carry_mode

    def checked_write(path, obj):
        if path.name == "schedule.json":
            _bind_output(path.parent, obj["jobs"], _identity(mode))
        elif "job" in obj and "error" in obj:
            obj = {**obj, **_identity(mode)}
        return write(path, obj)

    def rollout(env, *args, **kwargs):
        data = measured(env, *args, **kwargs)
        data.update(_identity(env.carry_mode), carry_ik=env.carry_ik)
        return data

    factory = partial(CarryReach, carry_mode=options.carry_mode)
    with (patch.object(evaluator, "Parser", partial(evaluator.Parser, parents=[parser])),
          patch.object(run, "write", checked_write),
          patch.object(robodojo, "make", factory),
          patch.object(dojo_transfer, "TransferServo", CarryServo),
          patch.object(dojo_feedback, "measured", rollout)):
        return dojo_transfer.main(rest)


if __name__ == "__main__":
    main()
