"""Recover unreachable downward wrist poses with bounded radial tilts."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from airdive.adapters import robodojo
from scripts import dojo_adaptive


def radial_goals(pose, bias, base, target):
    """Keep the desired tool centre while pulling the wrist toward its base."""
    p, rot = robodojo._link(pose)
    tip = np.array([bias, 0., 0.])
    start = p + rot.apply(tip)
    delta = np.asarray(target.xyz, dtype=float) - start
    outward = np.asarray(target.xyz[:2]) - np.asarray(base[:2])
    length = np.linalg.norm(outward)
    if length < .001:
        return
    axis = np.array([outward[1], -outward[0], 0.]) / length
    down = Rotation.from_euler("y", np.pi/2)
    # Change orientation gradually, keeping the finger travel line close to the
    # planned yaw. A short translation lets the elbow unbend near a limit.
    for angle, step in ((.24, .016), (.5, .012), (.73, .007), (.83, .002)):
        tilt = Rotation.from_rotvec(axis * angle)
        choices = [tilt * Rotation.from_euler("z", target.yaw + turn) * down
                   for turn in (0., np.pi)]
        relative = min((goal * rot.inv() for goal in choices), key=lambda r:r.magnitude())
        orient = Rotation.from_rotvec(robodojo._bounded(relative.as_rotvec(), .18)) * rot
        centre = start + robodojo._bounded(delta, step)
        yield np.r_[centre - orient.apply(tip), orient.as_quat()[[3, 0, 1, 2]]]


class RadialReach(robodojo.RoboDojo):
    def reset(self):
        self.ik_proposals = 0
        self.recoveries = 0
        return super().reset()

    def step(self, target):
        env = self._env
        if self._result is not None or env.end_flag[0] or self.steps >= self.max_steps:
            raise RuntimeError("RoboDojo episode has ended")
        if (target.arm not in self._robots or np.shape(target.xyz) != (3,) or
                not np.isfinite([*target.xyz, target.opening, target.yaw]).all() or
                not 0 <= target.opening <= 1):
            raise ValueError("Invalid X5 target")
        manager, robot = env.robot_manager, self._robots[target.arm]
        pose = manager.get_real_endpose(robot)[0]
        nominal = robodojo._link_goal(pose, robot.gripper_bias, target)
        self._grips[target.arm] = float(target.opening)
        candidates = radial_goals(pose, robot.gripper_bias, robot.default_root_pos, target)
        goals = {}
        for index in range(5):
            goal = nominal if index == 0 else next(candidates, None)
            if goal is None:
                break
            ik = manager.solve_ik(target_pose=goal, env_idx=0, robot=robot)
            self.ik_proposals += 1
            if ik["status"] == "Success":
                q = np.asarray(ik["joint_value"], dtype=float)
                if q.shape != (6,) or not np.isfinite(q).all():
                    raise ValueError("Invalid solution from X5 IK")
                goals[target.arm] = q
                if index:
                    self.recoveries += 1
                break
        if not goals:
            self._ik_misses += 1
        # Failed proposals cost compute time. A single command still advances
        # the native clock, including a hold if all candidates are infeasible.
        return self._advance(self._joints(), goals)

    def result(self):
        result = super().result()
        result.update(ik_proposals=self.ik_proposals, ik_recoveries=self.recoveries,
                      reach_sha=sha256(Path(__file__).read_bytes()).hexdigest())
        return result


def main(argv=None):
    with patch.object(robodojo, "RoboDojo", RadialReach):
        return dojo_adaptive.main(argv)


if __name__ == "__main__":
    main()
