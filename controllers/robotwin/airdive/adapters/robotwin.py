"""RoboTwin 2.0 adapter, pinned to the ea8b2112 simulator/evaluator interface."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from airdive.api import Arm, Camera, Observation, Target


_ARMS = ("left", "right")
# For the default aloha-agilex embodiment, get_arm_pose() and take_action()
# use the flange frame. The pad in link7.STL spans x=56..71 mm on its inner
# face, and the URDF joint origin is 84.57 mm in front of the flange.
_PAD = 0.08457 + (0.056 + 0.071) / 2
_CONFIGS = ("demo_clean", "demo_randomized")


@contextmanager
def _working_directory(root):
    # Relative paths are embedded in the upstream task and asset loaders.
    previous = Path.cwd()
    try:
        os.chdir(root)
        yield
    finally:
        os.chdir(previous)


def _camera(head):
    depth = np.asarray(head["depth"], dtype=np.float32) * 0.001
    rgb = np.ascontiguousarray(head["rgb"])
    K = np.asarray(head["intrinsic_cv"], dtype=float)
    E = np.asarray(head["extrinsic_cv"], dtype=float)
    if E.shape == (3, 4):
        E = np.vstack((E, [0., 0., 0., 1.]))
    if (depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8 or
            K.shape != (3, 3) or E.shape != (4, 4) or
            min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(K).all() or
            not np.isfinite(E).all()):
        raise ValueError("Malformed RoboTwin head-camera calibration or RGB-D frame")
    depth[(depth <= 0) | ~np.isfinite(depth)] = np.nan
    if not np.isfinite(depth).any() or np.ptp(rgb) == 0:
        raise ValueError("Empty RoboTwin camera buffer, check the SAPIEN renderer")
    return Camera(rgb, depth, K, np.linalg.inv(E))


def _support(camera):
    """Locate the dominant horizontal surface from measured depth, once per reset."""
    d = camera.depth[::3, ::3]
    y, x = np.indices(d.shape)
    coeff = camera.T[2, :3] @ np.linalg.inv(camera.K)
    z = camera.T[2, 3] + d * (3*x*coeff[0] + 3*y*coeff[1] + coeff[2])
    # Public 74 cm table and the possible height perturbation, with margin.
    z = z[np.isfinite(z) & (z > 0.67) & (z < 0.79)]
    if z.size < 25:
        raise ValueError("No depth returns near the RoboTwin work surface")
    heights, counts = np.unique(np.rint(z * 500), return_counts=True)
    peak = heights[counts.argmax()] / 500
    return float(np.median(z[np.abs(z - peak) <= .003]))


def _pinch(pose):
    """RoboTwin quaternions are scalar first. Local +X is the approach axis."""
    from scipy.spatial.transform import Rotation

    xyz = np.asarray(pose[:3], dtype=float)
    approach = Rotation.from_quat(np.roll(pose[3:7], -1)).as_matrix()[:, 0]
    return xyz + approach * _PAD


def _action(target: Target, poses, openings):
    if target.arm not in _ARMS or np.shape(target.xyz) != (3,):
        raise ValueError("RoboTwin requires left or right and a 3D target")
    if not np.isfinite([*target.xyz, target.opening, target.yaw]).all():
        raise ValueError("Non-finite RoboTwin target")
    # Each EE call plans a complete trajectory. Limit requested displacement
    # and let the common feedback loop reissue the goal if needed.
    start = _pinch(poses[target.arm])
    delta = np.asarray(target.xyz) - start
    tcp = start + delta * min(1., .15 / max(1e-9, np.linalg.norm(delta)))
    # Rz(yaw) @ Ry(pi/2) maps +X to -Z and leaves the jaws along +Y at yaw=0.
    c, s = np.cos(target.yaw/2), np.sin(target.yaw/2)
    # Choose the nearer of two equivalent grasps, a half turn apart.
    options = np.array([[c, -s, c, s], [-s, -c, -s, c]]) / np.sqrt(2)
    quat = options[np.abs(options @ poses[target.arm][3:7]).argmax()]
    commands = {key: np.r_[poses[key], openings[key]] for key in _ARMS}
    commands[target.arm] = np.r_[tcp + [0., 0., _PAD], quat, np.clip(target.opening, 0., 1.)]
    return np.concatenate([commands[key] for key in _ARMS])


class RoboTwin:
    # take_action(ee) executes an entire interpolated trajectory and ramps
    # gripper commands over its physics ticks, including contact checks.
    trajectory_actions = True

    def __init__(self, suite, task, seed, episode=0, config=None, root=None,
                 expert_check=True, instruction=None, test_num=100):
        if suite not in ("robotwin", *_CONFIGS):
            raise ValueError("Use suite=robotwin with config=demo_clean or demo_randomized")
        self.config = config or ("demo_clean" if suite == "robotwin" else suite)
        if self.config not in _CONFIGS or (suite in _CONFIGS and self.config != suite):
            raise ValueError(f"Invalid RoboTwin config {self.config!r} for {suite!r}")
        if not isinstance(expert_check, bool) or (expert_check and instruction is not None):
            raise ValueError("Custom language requires expert_check=false")
        path = root or os.getenv("ROBOTWIN_ROOT")
        if not path:
            raise ValueError("Set ROBOTWIN_ROOT to the RoboTwin 2.0 checkout")
        self.root = Path(path).expanduser().resolve()
        self.task, self.seed, self.episode = task, int(seed), int(episode)
        self.test_num, self.expert = int(test_num), expert_check
        if self.test_num <= 0 or self.episode < 0 or self.seed < 0:
            raise ValueError("Invalid episode, seed or language candidate count")
        self.custom = instruction
        self.steps = self.max_steps = 0
        self._env = None
        self._success = False

    def _setup(self):
        import yaml

        tasks = yaml.safe_load((self.root / "env_cfg/eval/all_tasks.yml").read_text())["tasks"]
        name = self.task
        if isinstance(name, int) and 0 <= name < len(tasks):
            name = tasks[name]
        if name not in tasks:
            raise ValueError(f"Unknown RoboTwin task {name!r}")
        scripts = str(self.root / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        api = importlib.import_module("eval_policy_xpolicylab")
        if Path(api.__file__).resolve().parent != Path(scripts):
            raise RuntimeError("Run separate RoboTwin checkouts in separate processes")
        cfg, robot = api.load_task_args(dict(task_name=name, task_config=self.config,
                                             policy_name="AirDive"))
        if robot != "aloha-agilex":
            raise ValueError("AirDive's RoboTwin calibration requires aloha-agilex")
        cfg.update(eval_mode=True, eval_video_log=False, render_freq=0, save_data=False)
        cfg["camera"]["collect_wrist_camera"] = False
        cfg["data_type"].update(depth=True, mesh_segmentation=False, actor_segmentation=False)
        self._env = env = api.class_decorator(name)
        setup = dict(now_ep_num=self.episode, seed=self.seed, is_test=True, **cfg)
        if self.expert:
            # Official evaluator-only validity check. No state, trajectory or
            # action from the screening run crosses the Observation boundary.
            env.setup_demo(**setup)
            info = env.play_once()
            if not (env.plan_success and env.check_success()):
                raise RuntimeError(f"RoboTwin rejected seed {self.seed} during expert screening")
            env.close_env()
            instruction = api.build_instruction(cfg, info, cfg["eval_instruction"],
                                                self.test_num, self.seed)
            if instruction == name:
                raise ValueError("RoboTwin failed to produce a natural-language instruction")
            self.language_source = cfg["eval_instruction"]
        elif self.custom is None:
            source = self.root / "description/task_instruction" / f"{name}.json"
            instruction = json.loads(source.read_text())["full_description"]
            self.language_source = "full_description"
        else:
            instruction, self.language_source = self.custom, "custom"
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("RoboTwin requires a nonempty instruction")
        env.setup_demo(**setup)
        env.set_instruction(instruction=instruction)
        self.max_steps = int(env.step_lim)
        self.steps = int(env.take_action_cnt)
        self._success = False
        self._table = None

    def reset(self):
        self.close()
        try:
            with _working_directory(self.root):
                self._setup()
            return self.observe()
        except BaseException:
            self.close()
            raise

    def _poses(self):
        return {arm: self._env.get_arm_pose(arm) for arm in _ARMS}

    def _commands(self):
        robot = self._env.robot
        return dict(left=float(robot.get_left_gripper_val()),
                    right=float(robot.get_right_gripper_val()))

    def proprio(self):
        # Use measured prismatic joint positions for grasp feedback. The
        # official gripper_val API returns the requested command even on contact.
        robot = self._env.robot
        qpos = robot.left_entity.get_qpos()  # ALOHA shares one articulation
        arms = {}
        for key, pose in self._poses().items():
            fingers = getattr(robot, key + "_gripper")
            indices = [robot.left_active_joints.index(f[0]) for f in fingers]
            full = getattr(robot, key + "_gripper_scale")[1]
            width = np.mean(qpos[indices]) / full
            arms[key] = Arm(_pinch(pose), float(np.clip(width, 0., 1.)))
        return arms

    def observe(self):
        frame = _camera(self._env.get_obs()["observation"]["head_camera"])
        if self._table is None:
            self._table = _support(frame)
        return Observation(self._env.get_instruction(), frame, self.proprio(), self._table)

    def step(self, target):
        if self._success or self.steps >= self.max_steps:
            raise RuntimeError("Cannot step a finished RoboTwin episode")
        action = _action(target, self._poses(), self._commands())
        self._env.take_action(action, action_type="ee")
        if self._env.take_action_cnt != self.steps + 1:
            raise RuntimeError("RoboTwin failed to advance exactly one native action")
        self.steps = int(self._env.take_action_cnt)
        self._success = bool(self._env.eval_success)
        return self._success or self.steps >= self.max_steps

    def result(self):
        return dict(success=self._success, config=self.config, expert_check=self.expert,
                    instruction_source=self.language_source, control="ee", depth=True)

    def close(self):
        if self._env is not None:
            env, self._env = self._env, None
            env.close_env()


def make(**kwargs):
    return RoboTwin(**kwargs)
