"""Optional wrist tilt for side contact on LIBERO, with the original OSC limits."""
import numpy as np
from scipy.spatial.transform import Rotation

from airdive.control import Servo as OriginalServo
from airdive.adapters.libero import _sensors


class Tilt:
    def __init__(self, base, pitch):
        self.base = base
        self.pitch = pitch

    def __getattr__(self, name):
        return getattr(self.base, name)

    def step(self, target):
        env = self.base
        robot = env._env.robots[0]
        site = robot.eef_site_id
        basis = np.eye(3)
        if isinstance(site, dict):
            site = site["right"]
            osc = robot.part_controllers["right"]
            if osc.input_ref_frame == "base":
                basis = np.asarray(osc.origin_ori).reshape(3, 3)
        current = env._env.sim.data.site_xmat[site].reshape(3, 3)
        c, s = np.cos(target.yaw), np.sin(target.yaw)
        goal = Rotation.from_euler("x", self.pitch).as_matrix() @ np.array(
            [[-s, c, 0.], [c, s, 0.], [0., 0., -1.]])
        if np.sum(goal[:, :2] * current[:, :2]) < 0:
            goal[:, :2] *= -1
        delta = Rotation.from_matrix(goal @ current.T).as_rotvec()
        xyz = target.xyz - env.proprio()["right"].xyz
        command = np.clip(np.r_[basis.T @ xyz / .05, basis.T @ delta / .5,
                                1. - 2. * target.opening], -1., 1.)
        raw, _, done, _ = env._env.step(command)
        env._raw = _sensors(raw, env._wrapped_images)
        env.steps += 1
        env._success = bool(done)
        return env._success or env.steps >= env.max_steps


class Servo(OriginalServo):
    def move(self, arm, xyz, opening, yaw, phase, *, pitch=0., **kwargs):
        old = self.env
        if not np.isfinite(pitch):
            raise ValueError("non-finite wrist pitch")
        if pitch:
            self.env = Tilt(old, pitch)
        start = len(self.log)
        try:
            return super().move(arm, xyz, opening, yaw, phase, **kwargs)
        finally:
            self.env = old
            if start < len(self.log):
                self.log[start]["pitch"] = float(pitch)
