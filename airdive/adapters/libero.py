"""RGB-D, single-arm OSC adapter for LIBERO, LIBERO-Plus and LIBERO-PRO.

Only the simulator process imports the benchmarks. Base and Plus have the
same import name and must be started in separate Python processes.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from pathlib import Path
import random

import numpy as np

from airdive.api import Arm, Camera, Observation, Target


HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
            "libero_10": 520}
PLUS_COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591,
               "libero_10": 2519}
PRO_SUFFIXES = ("swap", "lan", "object", "task", "env")


def _base_suite(suite, variant):
    if variant in ("base", "plus") and suite in HORIZONS:
        return suite
    if variant == "pro":
        name, _, suffix = suite.rpartition("_")
        if name in HORIZONS and suffix in PRO_SUFFIXES:
            return name
    raise ValueError(f"Invalid LIBERO suite {suite!r} for variant {variant!r}")


@lru_cache(maxsize=12)
def _benchmark(variant, name):
    module = "liberopro.liberopro" if variant == "pro" else "libero.libero"
    bm = import_module(module + ".benchmark")
    env_cls = import_module(module + ".envs").OffScreenRenderEnv
    suite = bm.get_benchmark(name)()
    expected = PLUS_COUNTS[name] if variant == "plus" else 10
    if suite.get_num_tasks() != expected:
        raise RuntimeError(f"Expected {expected} tasks in {name} ({variant}). "
                           "Check the LIBERO checkout on PYTHONPATH.")
    return suite, env_cls


def _task(variant, suite, name, index):
    base, env_cls = _benchmark(variant, name)
    if not 0 <= index < base.get_num_tasks():
        raise IndexError(f"Unknown task {index} in {variant}/{suite}")
    if variant == "pro":
        # PRO's published directories use the base filenames, even for
        # changed instructions. Resolve them explicitly on both supported layouts.
        import torch
        from liberopro.liberopro import get_libero_path

        item = base.get_task(index)
        bddl = Path(get_libero_path("bddl_files")) / suite / item.bddl_file
        init = Path(get_libero_path("init_states")) / suite / item.init_states_file
        if not bddl.is_file() or not init.is_file():
            raise FileNotFoundError(f"Missing PRO assets: {bddl} or {init}")
        # The official .pruned_init files are serialized NumPy arrays.
        states = torch.load(init, map_location="cpu", weights_only=False)
    else:
        bddl = base.get_task_bddl_file_path(index)
        states = base.get_task_init_states(index)
    return env_cls, str(bddl), states, base.get_task(index).language


def _camera(sim, rgb, zbuffer, flip):
    """MuJoCo normalized depth and OpenGL axes to metric OpenCV camera."""
    if flip:
        rgb, zbuffer = rgb[::-1], zbuffer[::-1]
    h, w = rgb.shape[:2]
    z = np.asarray(zbuffer).reshape(h, w)
    extent = sim.model.stat.extent
    near = extent * sim.model.vis.map.znear
    far = extent * sim.model.vis.map.zfar
    depth = near / (1.0 - z * (1.0 - near / far))
    depth[(z < 0) | (z >= 1)] = np.nan
    cid = sim.model.camera_name2id("agentview")
    f = 0.5 * h / np.tan(np.deg2rad(sim.model.cam_fovy[cid]) / 2)
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = sim.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1., -1., -1.])
    T[:3, 3] = sim.data.cam_xpos[cid]
    return Camera(np.ascontiguousarray(rgb, dtype=np.uint8),
                  np.ascontiguousarray(depth, dtype=np.float32), K, T)


def _support(camera):
    """Estimate the horizontal support plane from the dominant depth mode."""
    K, T = camera.K, camera.T
    d = camera.depth[::3, ::3]
    y, x = np.indices(d.shape)
    z = T[2, 3] + d * (T[2, 0] * (3*x - K[0, 2]) / K[0, 0]
                       + T[2, 1] * (3*y - K[1, 2]) / K[1, 1] + T[2, 2])
    z = z[np.isfinite(z) & (d > 0) & (d < 2.0)]
    if not z.size:
        raise ValueError("No valid depth for LIBERO support calibration")
    heights, counts = np.unique(np.rint(z / 0.003), return_counts=True)
    peak = heights[counts.argmax()] * 0.003
    return float(np.median(z[np.abs(z - peak) < 0.003]))


def _action(target, current, orientation, basis=None):
    """Panda's pad separation is along local X of the grip site."""
    from scipy.spatial.transform import Rotation

    if target.arm != "right" or np.shape(target.xyz) != (3,):
        raise ValueError("LIBERO expects a single right arm with a 3D target")
    if not np.isfinite([*target.xyz, target.opening, target.yaw]).all():
        raise ValueError("Non-finite LIBERO target")
    c, s = np.cos(target.yaw), np.sin(target.yaw)
    desired = np.array([[-s, c, 0.], [c, s, 0.], [0., 0., -1.]])
    # The symmetric gripper can reach the same hold with 180 degrees less yaw.
    if np.sum(desired[:, :2] * orientation[:, :2]) < 0:
        desired[:, :2] *= -1
    delta = Rotation.from_matrix(desired @ orientation.T).as_rotvec()
    # Both Panda OSC_POSE configs use 5 cm and 0.5 rad per axis. The newer
    # robosuite may request the deltas in the robot's base frame.
    xyz = np.asarray(target.xyz) - current
    if basis is not None:
        xyz, delta = basis.T @ xyz, basis.T @ delta
    grip = 1. - 2. * target.opening
    return np.clip(np.r_[xyz / 0.05, delta / 0.5, grip], -1., 1.)


def _sensors(raw, images):
    keys = ["robot0_eef_pos", "robot0_gripper_qpos"]
    if images:
        keys.extend(("agentview_image", "agentview_depth"))
    return {k: raw[k] for k in keys}


class Libero:
    def __init__(self, suite, task, seed, episode=0, variant="base", resolution=None):
        self.suite, self.variant = suite, variant
        self.name = _base_suite(suite, variant)
        self.index, self.seed, self.episode = int(task), int(seed), int(episode)
        if self.episode < 0 or (variant == "plus" and self.episode != 0):
            raise ValueError("Plus requires episode 0. Episode IDs cannot be negative.")
        self.resolution = int(resolution or (256 if variant == "plus" else 384))
        if variant == "plus" and self.resolution > 256:
            raise ValueError("LIBERO-Plus's fog filter supports at most 256 pixels")
        self.max_steps = HORIZONS[self.name]
        self.steps = 0
        self._env = None
        self._success = False

    def reset(self):
        self.close()
        cls, bddl, states, language = _task(self.variant, self.suite, self.name, self.index)
        if self.episode >= len(states):
            raise IndexError(f"Initial state {self.episode} outside [0, {len(states)})")
        random.seed(self.seed)
        np.random.seed(self.seed)
        # Plus corrupts RGB inside its step wrapper. Never replace that frame
        # with a clean re-render. Other suites can render only on demand.
        self._wrapped_images = self.variant == "plus"
        self._env = cls(bddl_file_name=bddl, camera_names=["agentview"],
                        camera_heights=self.resolution, camera_widths=self.resolution,
                        camera_depths=True, use_camera_obs=self._wrapped_images,
                        control_freq=20)
        self._instruction = self._env.language_instruction if self.variant == "pro" else language
        self._env.seed(self.seed)
        self._env.reset()
        self._env.set_init_state(np.asarray(states[self.episode]))
        self.steps, self._success, self._table = 0, False, None
        for _ in range(10):
            raw, _, done, _ = self._env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
            if done:
                raise RuntimeError("LIBERO terminal state during settling, before first action")
        self._raw = _sensors(raw, self._wrapped_images)
        return self.observe()

    def proprio(self):
        pos = np.asarray(self._raw["robot0_eef_pos"], dtype=float).copy()
        q = self._raw["robot0_gripper_qpos"]
        width = np.clip(abs(q[0] - q[1]) / 0.08, 0., 1.)
        return {"right": Arm(pos, float(width))}

    def observe(self):
        sim = self._env.sim
        if self._wrapped_images:
            from robosuite import macros

            rgb, zbuf = self._raw["agentview_image"], self._raw["agentview_depth"]
            flip = macros.IMAGE_CONVENTION == "opengl"
        else:
            rgb, zbuf = sim.render(width=self.resolution, height=self.resolution,
                                   camera_name="agentview", depth=True)
            flip = True
        frame = _camera(sim, rgb, zbuf, flip)
        if self._table is None:
            self._table = _support(frame)
        return Observation(self._instruction, frame, self.proprio(), self._table)

    def step(self, target):
        if self._success or self.steps >= self.max_steps:
            raise RuntimeError("Cannot step a finished LIBERO episode")
        # The OSC reference site is on the gripper. robot0_eef_quat instead
        # reports the flange orientation, before Panda's fixed tool rotation.
        robot = self._env.robots[0]
        site = robot.eef_site_id
        basis = None
        if isinstance(site, dict):  # robosuite 1.5 composite controller
            site = site["right"]
            osc = robot.part_controllers["right"]
            if osc.input_ref_frame == "base":
                basis = np.asarray(osc.origin_ori).reshape(3, 3)
        R = self._env.sim.data.site_xmat[site].reshape(3, 3)
        action = _action(target, self.proprio()["right"].xyz, R, basis)
        raw, _, done, _ = self._env.step(action)
        self._raw = _sensors(raw, self._wrapped_images)
        self.steps += 1
        # LIBERO BDDLBaseDomain.step returns the task predicate as done.
        self._success = bool(done)
        return self._success or self.steps >= self.max_steps

    def result(self):
        return {"success": self._success, "variant": self.variant,
                "settling_steps": 10, "resolution": self.resolution}

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None


def make(**kwargs):
    return Libero(**kwargs)
