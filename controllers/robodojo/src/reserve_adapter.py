"""RoboDojo X5, single layout, calibrated RGB-D research protocol.

Imports Isaac only on reset. The native client owns layouts, joint interpolation,
physics, step counts and rewards. AirDive supplies joint targets in process.
"""
from __future__ import annotations

import argparse
import atexit
import os
from contextlib import contextmanager
from pathlib import Path
import re
import sys
import uuid

import numpy as np

from airdive.api import Arm, Camera, Observation, Target


def _camera(view: dict) -> Camera:
    """Input is the native ObsManager's RGB and distance_to_image_plane."""
    rgb = np.asarray(view["color"])
    depth = np.asarray(view["depth"], dtype=np.float32).copy()
    K = np.asarray(view["intrinsic_matrix"], dtype=float)
    usd = np.asarray(view["extrinsic_matrix"], dtype=float)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError("Invalid RoboDojo head RGB-D buffers")
    if (K.shape != (3, 3) or usd.shape != (4, 4) or min(K[0, 0], K[1, 1]) <= 1
            or not np.isfinite(K).all() or not np.isfinite(usd).all()):
        raise ValueError("Missing RoboDojo camera calibration")
    depth[(depth <= 0) | ~np.isfinite(depth)] = np.nan
    if not np.isfinite(depth).any() or np.ptp(rgb) == 0:
        raise ValueError("Empty RoboDojo camera buffer, check the Isaac renderer")
    # Sensor +X right, +Y down, +Z forward. USD uses +Y up, -Z forward.
    return Camera(rgb.copy(), depth, K.copy(), usd @ np.diag([1., -1., -1., 1.]))


def _support(camera: Camera, mount_z: float) -> float:
    """Dominant horizontal depth surface in the vicinity of the X5 mounts."""
    d = camera.depth[::4, ::4]
    y, x = np.indices(d.shape)
    z_ray = camera.T[2, :3] @ np.linalg.inv(camera.K)
    z = camera.T[2, 3] + d * (4 * x * z_ray[0] + 4 * y * z_ray[1] + z_ray[2])
    z = z[np.isfinite(z) & (np.abs(z - mount_z) < .12)]
    if len(z) < 50:
        raise ValueError("Insufficient depth to calibrate X5 work surface")
    bins, counts = np.unique(np.rint(z / .003), return_counts=True)
    peak = .003 * bins[counts.argmax()]
    return float(np.median(z[np.abs(z - peak) <= .003]))


def _link(pose):
    from scipy.spatial.transform import Rotation

    p = np.asarray(pose, dtype=float)
    if p.shape != (7,) or not np.isfinite(p).all():
        raise ValueError("Invalid X5 end pose")
    return p[:3], Rotation.from_quat(p[[4, 5, 6, 3]])


def _bounded(delta, limit):
    return delta * min(1., limit / max(float(np.linalg.norm(delta)), 1e-8))


def _link_goal(pose, bias, target):
    """Move the pinch point and rotate link6, preserving the tool offset."""
    from scipy.spatial.transform import Rotation

    p, rot = _link(pose)
    # ARX X5 link6 approaches along local +X; finger travel is local ±Y.
    tip = np.array([bias, 0., 0.])
    pinch = p + rot.apply(tip)
    pinch += _bounded(np.asarray(target.xyz) - pinch, .024)
    down = Rotation.from_euler("y", np.pi / 2)
    choices = [Rotation.from_euler("z", target.yaw + turn) * down for turn in (0., np.pi)]
    relative = min((goal * rot.inv() for goal in choices), key=lambda r: r.magnitude())
    orient = Rotation.from_rotvec(_bounded(relative.as_rotvec(), .18)) * rot
    return np.r_[pinch - orient.apply(tip), orient.as_quat()[[3, 0, 1, 2]]]


@contextmanager
def _working_dir(root):
    # Some USD assets use ./Assets. Do not change the AirDive result directory.
    before = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(before)


_runtime = None


def _app(root):
    global _runtime
    if _runtime is not None:
        if _runtime[0] != root:
            raise RuntimeError("Start a separate process for a different RoboDojo checkout")
        return _runtime[1].app
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    # Kit also parses sys.argv. Keep AirDive's own command-line flags out of it.
    original_argv = sys.argv
    try:
        sys.argv = original_argv[:1]
        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        flags = ["--headless", "--enable_cameras"]
        experience = os.environ.get("AIRDIVE_KIT_EXPERIENCE")
        if experience:
            flags.extend(["--experience", str(Path(experience).resolve(strict=True))])
        args = parser.parse_args(flags)
        args.video = True
        args.kit_args = (" --/app/extensions/registryEnabled=false"
                         " --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0"
                         " --/physics/cudaDevice=0 --/plugins/carb.tasking.plugin/threadCount=8"
                         " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera")
        log = os.getenv("AIRDIVE_KIT_LOG")
        if log:
            args.kit_args += f" --/log/file={log}"
        add_zero_delay_kit_args(args)
        launcher = AppLauncher(args)
        mirror = os.getenv("AIRDIVE_OFFLINE_ASSETS")
        if mirror:
            import omni.client
            directory = Path(mirror).resolve(strict=True)
            omni.client.set_retries(0, 0, 0)
            for domain in ("omniverse-content-production.s3-us-west-2.amazonaws.com",
                           "omniverse-content-production.s3.us-west-2.amazonaws.com"):
                omni.client.set_alias(f"https://{domain}/", directory.as_uri() + "/")
    finally:
        sys.argv = original_argv
    _runtime = (root, launcher)
    atexit.register(launcher.app.close)
    return launcher.app


def _configure_fabric(sim, scene, isaac_version):
    """Respect the simulator's CPU restriction for articulated assets."""
    if not isaac_version.startswith("6."):
        return
    # With CPU physics, RoboDojo drops jointed objects when Fabric is on.
    # The simulator selects the backend itself for cloth scenes.
    if "Garment" in scene:
        return
    if sim.get("device", "cpu") == "cpu" and "Articulation" in scene:
        sim["use_fabric"] = False
    else:
        sim["use_fabric"] = True


def _configuration(root, task, seed):
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    base = root / "env_cfg"
    cfg = load_yaml(base / "arx_x5.yml")
    cfg.update(task_name=task, num_envs=1, device_id=0, eval_batch=False,
               policy_name="AirDive", seed=seed, additional_info="rgbd")
    parts = {name: load_yaml(base / name / (cfg["config"][name] + ".yml"))
             for name in ("sim", "camera", "scene", "robot")}
    parts["sim"]["scene"]["num_envs"] = 1
    parts["sim"]["seed"] = [0]
    from importlib.metadata import version
    parts["task_env"] = load_yaml(root / "task" / "RoboDojo" / "config" / (task + ".yml"))
    _configure_fabric(parts["sim"], parts["task_env"], version("isaacsim"))
    cfg["observation"]["vision"].update(depth=True, intrinsic_matrix=True, extrinsic_matrix=True)
    parts.update(eval_cfg=cfg, deploy_cfg={"policy_name": "AirDive", "port": 0})
    config = process_randomization(OmegaConf.create(parts))
    config, limit = process_config(config, task_name=task)
    config.camera.default_frequency = cfg["observation"]["collect_freq"]
    config.camera.annotator.cam_head.distance_to_image_plane_capture = {
        "type": "distance_to_image_plane", "device": "cpu",
    }
    config.eval_cfg.eval_num = int(limit)
    return config


class _InProcess:
    """The native environment calls reset on its client even for local policies."""

    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise RuntimeError(f"Unexpected RoboDojo RPC {func_name}")


def _create(root, task, seed, episode):
    app = _app(root)
    from src.eval_client import eval_env

    cfg = _configuration(root, task, seed)
    # eval_num counts valid trials. The native SeedManager can include
    # further layouts for an environment the native runner has excluded.
    # Only the sealed fallback manifest may name one of these layouts.
    if episode >= cfg.eval_cfg.eval_num:
        import json
        roster = json.loads((Path(__file__).resolve().parent / "extras.json").read_bytes())
        job = dict(suite="robodojo", task=task, seed=int(seed), episode=int(episode))
        if (cfg.eval_cfg.eval_num != 50 or not any(r["jobs"][0]["job"] == job for r in roster)):
            raise ValueError("Layout not in sealed native reserve list")
    # Isolate the network constructor only. Do not patch the simulator, reward
    # manager, task, seed manager or files in the checkout.
    client = eval_env.WsModelClient
    prior_id = os.environ.get("ROBODOJO_RUN_ID")
    try:
        os.environ["ROBODOJO_RUN_ID"] = "airdive_" + uuid.uuid4().hex
        eval_env.WsModelClient = _InProcess
        return eval_env.create_eval_env(cfg, app)
    finally:
        eval_env.WsModelClient = client
        if prior_id is None:
            os.environ.pop("ROBODOJO_RUN_ID", None)
        else:
            os.environ["ROBODOJO_RUN_ID"] = prior_id


class RoboDojo:
    def __init__(self, suite, task, seed, episode=0, root=None):
        if suite != "robodojo" or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", str(task)):
            raise ValueError("Expected suite=robodojo and a native task name")
        self.task = str(task)
        self.seed, self.episode = int(seed), int(episode)
        if min(self.seed, self.episode) < 0:
            raise ValueError("Negative seed or layout")
        path = root or os.getenv("ROBODOJO_ROOT")
        if not path:
            raise ValueError("Set ROBODOJO_ROOT to the installed RoboDojo checkout")
        self.root = Path(path).expanduser().resolve()
        self.steps = self.max_steps = self._ik_misses = 0
        self._env = self._result = None

    def reset(self) -> Observation:
        self.close()
        layout = self.root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(self.seed)
        for required in (self.root / "src/eval_client/eval_env.py",
                         self.root / "task/RoboDojo/tasks" / (self.task + ".py"),
                         self.root / "Assets/Robots/x5/curobo.yml",
                         layout / f"{self.task}_{self.episode}.json"):
            if not required.is_file():
                raise FileNotFoundError(required)
        self.steps = self._ik_misses = 0
        self._result = None
        with _working_dir(self.root):
            env = self._env = _create(self.root, self.task, self.seed, self.episode)
            # SeedManager numbers sorted files starting at zero. Reject a
            # partial layout folder that would silently shift the requested ID.
            expected = f"{self.task}_{self.episode}.json"
            entry = env.seed_manager.seed_info.get(self.episode)
            if not entry or Path(entry["scene_layout"]).name != expected:
                raise ValueError("Non-contiguous RoboDojo layout files")
            env.reset(seed=[self.episode])
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
            if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
                env.query_support_arm_traj(env_idx=0)
            self.max_steps = int(env.step_lim)
            self._robots = {r.arm_name.split("_")[0]: r for r in env.robot_manager.robot_list
                            if r.type == "target" and r.robot_name == "x5"}
            if set(self._robots) != {"left", "right"} or self.max_steps <= 0 or env.end_flag[0]:
                raise RuntimeError("Expected a viable dual-X5 RoboDojo layout")
            self._grips = {side: 1.0 for side in self._robots}
            self._home = self._joints()
            self._home_steps = 0
            self._home_reached = None
            self._table_z = None
        return self.observe()

    def _joints(self):
        manager = self._env.robot_manager
        joints = {name: np.array(manager.get_joint(r)[0], dtype=float, copy=True)
                  for name, r in self._robots.items()}
        if any(q.shape != (6,) or not np.isfinite(q).all() for q in joints.values()):
            raise ValueError("Invalid X5 joint encoders")
        return joints

    def proprio(self) -> dict[str, Arm]:
        manager = self._env.robot_manager
        arms = {}
        for side, robot in self._robots.items():
            pos, rot = _link(manager.get_real_endpose(robot)[0])
            gap = manager.get_end_effector_real_val(robot)[0][0]
            if not np.isfinite(gap):
                raise ValueError("Non-finite X5 gripper encoder")
            # X5 joints physically stop at 0 although the close command is negative.
            opening = float(np.clip(gap / robot.gripper_scale[1], 0, 1))
            arms[side] = Arm(pos + rot.apply([robot.gripper_bias, 0., 0.]), opening)
        return arms

    def observe(self) -> Observation:
        with _working_dir(self.root):
            raw = self._env.get_obs()
        cam = _camera(raw["vision"]["cam_head"])
        if self._table_z is None:
            self._table_z = _support(cam, self._robots["left"].default_root_pos[2])
        instruction = raw["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Empty native instruction")
        return Observation(instruction, cam, self.proprio(), self._table_z)

    def step(self, target: Target) -> bool:
        env = self._env
        if self._result is not None or env.end_flag[0] or self.steps >= self.max_steps:
            raise RuntimeError("RoboDojo episode has ended")
        if (target.arm not in self._robots or np.shape(target.xyz) != (3,)
                or not np.isfinite([*target.xyz, target.opening, target.yaw]).all()
                or not 0 <= target.opening <= 1):
            raise ValueError("Invalid X5 target")
        manager = env.robot_manager
        self._grips[target.arm] = float(target.opening)
        robot = self._robots[target.arm]
        goal = _link_goal(manager.get_real_endpose(robot)[0], robot.gripper_bias, target)
        ik = manager.solve_ik(target_pose=goal, env_idx=0, robot=robot)
        joints = self._joints()
        if ik["status"] == "Success":
            goals = {target.arm: np.asarray(ik["joint_value"])}
        else:
            self._ik_misses += 1  # hold position, consume a native action
            goals = {}
        return self._advance(joints, goals)

    def _advance(self, joints, goals):
        env = self._env
        action = {}
        for side, q in joints.items():
            delta = goals.get(side, q) - q
            scale = min(1., .16 / max(float(np.abs(delta).max()), 1e-8))
            action[side + "_arm_joint_state"] = q + delta * scale
            action[side + "_ee_joint_state"] = [self._grips[side]]
        with _working_dir(self.root):
            env.take_action(action)
        if int(env.take_action_cnt[0]) != self.steps + 1:
            raise RuntimeError("RoboDojo did not advance exactly one policy action")
        self.steps += 1
        if 0 in env.unstable_envs:
            raise RuntimeError("RoboDojo marked this layout unstable")
        return bool(env.end_flag[0])

    def home(self) -> bool:
        """Open both grippers and return to reset encoders within the native budget."""
        if self._result is not None:
            raise RuntimeError("RoboDojo episode is already scored")
        self._grips = {side: 1. for side in self._robots}
        while True:
            joints, arms = self._joints(), self.proprio()
            self._home_reached = all(
                np.max(np.abs(q - self._home[side])) < .025 and arms[side].opening > .93
                for side, q in joints.items()
            )
            if (self._home_reached or self._env.end_flag[0]
                    or self.steps >= self.max_steps or self._home_steps >= 32):
                return bool(self._env.end_flag[0])
            self._advance(joints, self._home)
            self._home_steps += 1

    def result(self) -> dict:
        if self._result is None:
            env = self._env
            if 0 in env.unstable_envs:
                raise RuntimeError("Unstable RoboDojo layout has no score")
            # The native success flag starts at True. Follow Verified run_eval's
            # final-check rule whenever a policy returns before termination.
            with _working_dir(self.root):
                if env.end_flag[0]:
                    success = bool(env.success[0])
                else:
                    success = bool(env.reward_manager.get_reward(final_check=True)[0] > .999)
                score = 100. if success else float(env.reward_manager.get_score(reward_lst=[0.])[0])
            if not np.isfinite(score):
                raise ValueError("Non-finite native RoboDojo score")
            self._result = dict(success=success, score=score, layout_id=self.episode,
                                ik_misses=self._ik_misses, protocol="robodojo_rgbd",
                                home_steps=self._home_steps, home_reached=self._home_reached)
        return self._result.copy()

    def close(self):
        if self._env is not None:
            env, self._env = self._env, None
            with _working_dir(self.root):
                env.close()


def make(**kwargs) -> RoboDojo:
    return RoboDojo(**kwargs)
