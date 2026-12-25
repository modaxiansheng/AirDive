"""AirDive's typed RGB-D tool loop for the frozen PyRUA-Lean RoboDojo X5 host.

A trusted caller supplies the simulator callbacks. Decisions are data, never source code.
This module never starts a simulator, model, service or evaluation by itself.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import monotonic
import math

import numpy as np
from pyrualean import Ledger, EpisodeFinished, ToolError
from pyrualean.hosts import xpolicylab_robodojo as xpl, robodojo_tools as tools
from pyrualean.hosts.robodojo_native import NativeToolkit, CAMERAS, Cancelled
from pyrualean.robodojo_xpl import RobodojoOfficialRobot

UPSTREAM = "ef8fe6c570445f99156707b451555f14b755f1d0"
ARMS = ("left", "right")
_OPS = {
    "state": (), "image": ("camera",),
    "back_project": ("row", "col", "camera"),
    "locate": ("text_prompt", "camera", "min_score"),
    "segment": ("text_prompt", "camera", "min_score"),
    "move_pose": ("xyz", "arm", "gripper", "pitch", "yaw", "roll", "path"),
    "grip": ("arm", "gripper", "opening"), "home": ("arm",), "stop": (),
}


def _finite(x, n):
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size != n or not np.isfinite(a).all():
        raise ValueError("Invalid X5 numeric field")
    return a


def _observation(obs):
    if type(obs) is not dict or xpl.lacking(obs):
        raise ValueError("Missing RoboDojo RGB-D calibration, no RGB fallback")
    text = obs.get("instruction") or obs.get("instructions")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing task instruction")
    # Whitelist observation, camera and proprioception fields. Do not carry simulator
    # reward, layout ids or arbitrary extra file names into the upstream artifact writer.
    vision, state = {}, {}
    for key in CAMERAS:
        src = obs["vision"].get(key)
        if not src:
            continue
        rgb = np.asarray(src["color"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Invalid RGB")
        cam = {k:src[k] for k in ("color", "depth", "distance_to_image_plane", "approximate_depth",
                                 "intrinsic_matrix", "extrinsic_matrix", "extrinsics_matrix", "shape")
               if k in src}
        d = tools.depth_image(cam)
        if key == "cam_head" or d is not None:
            k = np.asarray(cam.get("intrinsic_matrix"))
            t = np.asarray(tools.extrinsic_of(cam))
            if (d is None or d.shape != rgb.shape[:2] or not np.any(np.isfinite(d) & (d>0))
                    or k.shape != (3,3) or t.shape != (4,4) or not np.isfinite(k).all()
                    or not np.isfinite(t).all() or min(k[0,0],k[1,1]) <= 0):
                raise ValueError("Invalid RGB-D buffers")
        vision[key] = cam
    for arm in ARMS:
        for suffix,n in (("_arm_joint_state",6), ("_ee_joint_state",1), ("_ee_pose",7)):
            key = arm + suffix
            state[key] = _finite(obs["state"][key], n).tolist()
        if abs(np.linalg.norm(state[arm+"_ee_pose"][3:]) - 1.) > 0.02:
            raise ValueError("Invalid X5 quaternion")
    return dict(instruction=text, vision=vision, state=state)


class _Env:
    def __init__(self, obs, step_joint, ended, max_steps, deadline):
        self.obs = _observation(obs)
        self.step_joint, self.ended = step_joint, ended
        self.steps, self.limit, self.deadline = 0, max_steps, deadline
        self.first_action_at = None
        self.failed = False

    def get_obs(self):
        return self.obs

    def episode_over(self):
        return self.failed or self.steps >= self.limit or monotonic() >= self.deadline or bool(self.ended())

    def get_status(self):
        return {"step":self.steps, "step_limit":self.limit, "over":self.episode_over()}

    def step(self, action):
        if self.episode_over():
            raise Cancelled()
        if set(action) != {a+s for a in ARMS for s in ("_arm_joint_state","_ee_joint_state")}:
            raise ValueError("Unexpected joint action schema")
        for arm in ARMS:
            _finite(action[arm+"_arm_joint_state"],6)
            g = _finite(action[arm+"_ee_joint_state"],1)[0]
            if not 0 <= g <= 1:
                raise ValueError("Invalid gripper command")
        if self.first_action_at is None:
            self.first_action_at = monotonic()
        # If take_action or the next observation fails, never retry an ambiguous step.
        self.failed = True
        try:
            fresh = self.step_joint(action)
            self.steps += 1
            self.obs = _observation(fresh)
        except Exception as exc:
            import sys, traceback
            print("native action rejected", self.steps, type(exc).__name__, str(exc)[:350], file=sys.stderr, flush=True)
            traceback.print_exc(limit=7)
            raise
        self.failed = False
        return self.obs, 0., self.episode_over(), {"status": self.get_status()}


def _validate(msg):
    if type(msg) is not dict or type(msg.get("op")) is not str or msg["op"] not in _OPS:
        raise ValueError("Use one allowed tool call")
    op = msg["op"]
    kwargs = {k:v for k,v in msg.items() if k != "op"}
    if set(kwargs) - set(_OPS[op]):
        raise ValueError("Unexpected argument")
    if "camera" in kwargs and kwargs["camera"] not in CAMERAS:
        raise ValueError("Unknown camera")
    if "arm" in kwargs and kwargs["arm"] not in (ARMS+("both",) if op=="home" else ARMS):
        raise ValueError("Unknown arm")
    if op == "back_project" and any(type(kwargs.get(k)) is not int for k in ("row","col")):
        raise ValueError("Specify integer row, col")
    def numeric(v):
        return type(v) in (int,float) and abs(v) < 1e6 and math.isfinite(v)
    if op == "move_pose":
        xyz = kwargs.get("xyz")
        if type(xyz) not in (list,tuple) or len(xyz)!=3 or not all(numeric(v) for v in xyz):
            raise ValueError("Expected a finite XYZ triple")
        if kwargs.get("path","auto") not in ("line","joint","auto"):
            raise ValueError("Invalid path")
    if op=="grip" and not {"arm","gripper"} <= set(kwargs):
        raise ValueError("Missing arm or gripper")
    if "gripper" in kwargs and (type(kwargs["gripper"]) is not int or kwargs["gripper"] not in (-1,0,1)):
        raise ValueError("Invalid gripper")
    for name in ("pitch","yaw","roll","opening","min_score"):
        if name in kwargs and not numeric(kwargs[name]):
            raise ValueError("Invalid number")
    for name in ("opening","min_score"):
        if name in kwargs and not 0<=kwargs[name]<=1:
            raise ValueError("Invalid range")
    if op in ("segment","locate"):
        p = kwargs.get("text_prompt")
        if type(p) is not str or not p.strip() or len(p)>256:
            raise ValueError("Invalid text prompt")
    return op,kwargs


class Session:
    def __init__(self, native_obs, step_joint, verdict, out_dir, *, max_steps, max_calls,
                 timeout_s, ended, segmenter):
        if any(type(n) is not int or n<=0 for n in (max_steps,max_calls)):
            raise ValueError("Expected positive integer budgets")
        if type(timeout_s) not in (int,float) or not math.isfinite(timeout_s) or timeout_s<=0:
            raise ValueError("Expected a finite positive timeout")
        self.start = monotonic()
        self.limit, self.calls, self.closed = max_calls, 0, False
        self.env = _Env(native_obs, step_joint, ended, max_steps, self.start+timeout_s)
        self.verdict = verdict
        path = Path(out_dir)
        if (path/"steps").exists():
            raise FileExistsError("Use a separate output directory per trial")
        self.has_segmenter = segmenter is not None
        # Verdict is never read during motion. RoboDojo initializes success=True.
        self.toolkit = NativeToolkit(self.env, segmenter, path, colour_only=False)
        self.ledger = Ledger()
        self.robot = RobodojoOfficialRobot(xpl.make_backend(self.toolkit), ledger=self.ledger,
                                            primitives="no-vla")

    def call(self, msg):
        if self.closed or self.calls>=self.limit or self.env.episode_over():
            raise EpisodeFinished("stopped")
        self.calls += 1
        op, args = _validate(msg)
        if op == "stop":
            self.closed = True
            return {"stopped":True}
        if op in ("locate","segment") and not self.has_segmenter:
            raise ValueError("Segmentation unavailable")
        if "camera" in _OPS[op] and args.get("camera","cam_head") not in self.env.obs["vision"]:
            raise ValueError("Camera absent")
        if op == "image":
            return self.robot.image(**args).copy()
        method = {"state":self.robot.state, "back_project":self.robot.back_project,
                  "move_pose":self.robot.move_to, "grip":self.robot.set_gripper,
                  "home":self.robot.home, "locate":self.robot.locate, "segment":self.robot.segment}[op]
        return asdict(method(**args))

    def run(self, decide):
        """decide(view) returns one tool dict. No reward or success is exposed to it."""
        history = []
        while not self.closed and self.calls < self.limit and not self.env.episode_over():
            request = decide({"state":asdict(self.robot.state()),
                              "image":self.robot.image("cam_head").copy(),
                              "last":history[-1] if history else None,
                              "remaining_steps":self.env.limit-self.env.steps,
                              "remaining_calls":self.limit-self.calls,
                              "segmentation":self.has_segmenter})
            try:
                response = self.call(request)
            except EpisodeFinished:
                break
            except (ToolError, ValueError) as exc:
                if self.env.failed:
                    raise
                response = {"error":str(exc)[:300]}
            history.append(response)
        self.closed = True
        self.toolkit.close()
        if self.env.failed or self.env.steps != self.ledger.env_steps():
            raise RuntimeError(f"Inconsistent native joint-action accounting: failed={self.env.failed}, session={self.env.steps}, ledger={self.ledger.env_steps()}")
        first = self.env.first_action_at
        result = {"steps":self.env.steps, "calls":self.calls,
                  "first_joint_dispatch_ms":None if first is None else 1000*(first-self.start),
                  "ledger":[r.to_dict() for r in self.ledger.records]}
        if self.verdict is not None:
            success = self.verdict()
            if type(success) is not bool:
                raise ValueError("A final native verdict must be boolean")
            result["success"] = success
        return result


def start_rgbd(native_obs, step_joint, verdict, out_dir, *, max_steps, max_calls=32,
               timeout_s=120., ended=lambda:False, segmenter=None):
    """step_joint(dict) -> fresh raw observation. ended() checks only native end_flag.
    verdict() -> bool once after run, or None for offline checks. Must not read
    the initial success bit. No automatic simulator reset, homing or grading.
    """
    return Session(native_obs, step_joint, verdict, out_dir, max_steps=max_steps,
                   max_calls=max_calls, timeout_s=timeout_s, ended=ended, segmenter=segmenter)
