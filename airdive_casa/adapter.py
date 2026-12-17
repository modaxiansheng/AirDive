"""Use the installed RoboCasa Gym interface with the left view's RGB and depth.

The policy receives a calibrated camera, the measured grip pose, the finger
separation and the instruction. The mobile base and torso stay in arm mode.
"""
from __future__ import annotations

import time

import numpy as np

from airdive.adapters.libero import _action, _support
from airdive.api import Arm, Camera, Observation


VIEW = "robot0_agentview_left"
IMAGE = f"video.{VIEW}"
LANGUAGE = "annotation.human.task_description"


def camera(sim, raw):
    """Gym already flips OpenGL images. Depth is still in z-buffer units."""
    rgb = np.ascontiguousarray(raw[IMAGE], dtype=np.uint8)
    h, w, _ = rgb.shape
    z = np.asarray(raw[IMAGE + "_depth"], dtype=float).reshape(h, w)
    model = sim.model
    near = model.vis.map.znear * model.stat.extent
    far = model.vis.map.zfar * model.stat.extent
    depth = near / (1. - z * (1. - near / far))
    depth[(z < 0.) | (z >= 1.)] = np.nan
    cid = model.camera_name2id(VIEW)
    f = h / (2 * np.tan(np.deg2rad(model.cam_fovy[cid]) / 2))
    K = np.array([[f, 0., (w-1)/2], [0., f, (h-1)/2], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, 3] = sim.data.cam_xpos[cid]
    T[:3, :3] = sim.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1., -1., -1.])
    return Camera(rgb, depth, K, T)


def action(target, position, orientation, basis):
    arm = _action(target, position, orientation, basis)
    return {
        "action.end_effector_position": arm[:3],
        "action.end_effector_rotation": arm[3:6],
        "action.gripper_close": np.array([float(arm[6] > 0.)]),
        "action.base_motion": np.zeros(4),
        "action.control_mode": np.zeros(1),
    }


def make(task, split, seed):
    import gymnasium as gym
    import robocasa  # noqa: F401  Registers the native Gym tasks.
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    limit = int(get_task_horizon(task))
    env = gym.make(f"robocasa/{task}", split=split, seed=seed, control_freq=20,
                   camera_depths=[True, False, False], disable_env_checker=True)
    return Kitchen(env, seed, limit)


class Kitchen:
    def __init__(self, gym_env, seed, limit):
        self.gym, self.seed, self.max_steps = gym_env, seed, limit

    def reset(self):
        self.raw, _ = self.gym.reset(seed=self.seed)
        self.native = self.gym.unwrapped.env
        self.robot = self.native.robots[0]
        self.site = self.robot.eef_site_id["right"]
        self.steps = 0
        self.terminal = self.success = False
        self.first_motion_ms = self.first_motion_m = self.last = None
        self.timestamps = []
        self.table_z = None
        obs = self.observe()
        self.origin = obs.arms["right"].xyz.copy()
        self.start = time.perf_counter()
        return obs

    def proprio(self):
        xyz = self.native.sim.data.site_xpos[self.site].copy()
        q = self.raw["state.gripper_qpos"]
        width = np.clip(abs(q[0] - q[1]) / .08, 0., 1.)
        return {"right": Arm(xyz, float(width))}

    def observe(self):
        view = camera(self.native.sim, self.raw)
        if self.table_z is None:
            self.table_z = _support(view)
        return Observation(self.raw[LANGUAGE], view, self.proprio(), self.table_z)

    def step(self, target):
        if self.terminal:
            raise RuntimeError("RoboCasa episode already terminated")
        state = self.native.sim.data
        cc = self.robot.composite_controller
        frame = cc.part_controllers["right"].input_ref_frame
        if frame not in ("base", "world"):
            raise ValueError("Unsupported OSC reference frame")
        basis = cc.get_controller_base_pose("right")[1] if frame == "base" else None
        cmd = action(target, state.site_xpos[self.site], state.site_xmat[self.site].reshape(3, 3), basis)
        if self.last is not None:
            wait = self.last + .05 - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        self.last = time.perf_counter()
        self.timestamps.append(self.last)
        self.raw, _, done, truncated, info = self.gym.step(cmd)
        self.steps += 1
        if self.first_motion_ms is None:
            distance = float(np.linalg.norm(self.proprio()["right"].xyz - self.origin))
            if distance >= .001:
                self.first_motion_ms = (time.perf_counter()-self.start)*1000
                self.first_motion_m = distance
        self.success = bool(info["success"])
        self.terminal = bool(self.success or done or truncated or self.steps >= self.max_steps)
        return self.terminal

    def result(self):
        return dict(success=self.success, camera=VIEW, depth=True, mobile_base=False,
                    controller="OSC_POSE", table_z=self.table_z)

    def timing(self):
        stamps = self.timestamps
        hz = (len(stamps)-1)/(stamps[-1]-stamps[0]) if len(stamps) > 1 else None
        return dict(first_motion_ms=self.first_motion_ms, first_motion_m=self.first_motion_m,
                    control_hz=hz, origin_xyz=self.origin.tolist())

    def close(self):
        self.gym.close()
