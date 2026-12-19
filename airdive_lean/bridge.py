"""Single-episode bridge from a reset dev-v3 RoboDojo adapter to lean_rgbd.

Only the caller owns reset, output paths and close. Call on Isaac's main thread.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from airdive.adapters import robodojo as rb


_ARMS = ("left", "right")
_ACTION = {a + suffix: size for a in _ARMS
           for suffix, size in (("_arm_joint_state", 6), ("_ee_joint_state", 1))}
_STATE = {**_ACTION, **{a + "_ee_pose": 7 for a in _ARMS}}
_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def _values(data, fields, *, action=False):
    if not isinstance(data, dict) or (action and data.keys() != fields.keys()):
        raise ValueError("Expected a dual X5 state or exactly four joint commands")
    out = {}
    for name, size in fields.items():
        v = np.asarray(data.get(name))
        if (v.dtype.kind not in "fiu" or v.size != size or not np.isfinite(v).all()
                or (action and v.shape != (size,))):
            raise ValueError(f"Invalid {name} (shape {v.shape}, expected {size} finite values)")
        vec = v.reshape(-1).astype(float)
        if action and size == 1 and not 0 <= vec[0] <= 1:
            raise ValueError(f"Invalid normalized gripper command {name}")
        if size == 7 and abs(np.linalg.norm(vec[3:]) - 1) > .02:
            raise ValueError(f"Invalid quaternion in {name}")
        out[name] = vec.tolist()
    return out


def public_obs(raw):
    """Keep only camera packets, X5 joint and link6 readings, and the live instruction."""
    text = raw.get("instruction")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing native instruction")
    state = _values(raw.get("state"), _STATE)
    cameras = {}
    for name in _CAMERAS:
        view = raw["vision"].get(name)
        if view is None and name != "cam_head":
            continue
        if not isinstance(view, dict):
            raise ValueError(f"Missing {name}")
        rgb = np.asarray(view.get("color"))
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError(f"Invalid color in {name}")
        cam = dict(color=rgb, shape=rgb.shape)
        depth = view.get("depth")
        if depth is None:
            depth = view.get("distance_to_image_plane")
        if depth is not None or name == "cam_head":
            d = np.asarray(depth)
            if d.ndim == 3 and d.shape[-1] == 1:
                d = d[..., 0]
            if (d.shape != rgb.shape[:2] or d.dtype.kind != "f"
                    or not np.any(np.isfinite(d) & (d > 0))):
                raise ValueError(f"Invalid native metric depth in {name}")
            cam["depth"] = d
        # NativeToolkit performs the USD-to-OpenCV conversion itself.
        for key, shape in (("intrinsic_matrix", (3, 3)), ("extrinsic_matrix", (4, 4))):
            value = view.get(key)
            if value is None and key == "extrinsic_matrix":
                value = view.get("extrinsics_matrix")
            if value is None and "depth" not in cam:
                continue
            matrix = np.asarray(value, dtype=float)
            if (matrix.shape != shape or not np.isfinite(matrix).all()
                    or (shape == (3, 3) and min(matrix[0, 0], matrix[1, 1]) <= 0)):
                raise ValueError(f"Invalid {key} in {name}")
            cam[key] = matrix
        cameras[name] = cam
    return dict(vision=cameras, state=state, instruction=text)


class NativeBridge:
    """Bind to a freshly reset adapter. No retry after a possibly consumed action."""

    def __init__(self, adapter, *, feedback="encoder"):
        if feedback not in ("encoder", "client_ee_joint_state"):
            raise ValueError("Unknown gripper feedback source")
        self.feedback = feedback
        self._adapter = adapter
        self._native = adapter._env
        if (self._native is None or adapter.steps != 0 or adapter._result is not None
                or adapter.max_steps <= 0 or adapter.max_steps != int(self._native.step_lim)):
            raise RuntimeError("Expected an unscored, reset dev-v3 adapter at step zero")
        self._failed = self._scored = self._started = False
        self._opening_path = None
        self.opening_log = []
        self.max_steps = int(adapter.max_steps)
        self._check()
        if self.ended():
            raise RuntimeError("Cannot bind a finished episode")
        self.native_obs = self._observe()
        if self.ended():
            raise RuntimeError("Episode ended during initial capture")

    def _check(self):
        a, native = self._adapter, self._native
        if self._failed or self._scored or a._result is not None or a._env is not native:
            raise RuntimeError("Episode is no longer active")
        if 0 in native.unstable_envs:
            raise RuntimeError("Unstable RoboDojo environment")
        if int(native.take_action_cnt[0]) != a.steps:
            raise RuntimeError("Native action counter differs from dev-v3")

    def _observe(self):
        with rb._working_dir(self._adapter.root):
            raw = self._native.get_obs()
            proprio = self._adapter.proprio()
        self._check()
        # Raw ee_joint_state is derived from prev_control in RoboDojo d419d61.
        # The upstream RGB controller expects that scale for _keep and width_m.
        # Our RGB-D controllers use the finger encoders. Always log both signals.
        state = raw["state"].copy()
        record = {"step": self._adapter.steps}
        for arm in _ARMS:
            key = arm + "_ee_joint_state"
            target = _values(state, {key: 1})[key][0] if key in state else None
            opening = float(proprio[arm].opening)
            if not 0 <= opening <= 1:
                raise ValueError(f"Invalid measured opening {arm}")
            if self.feedback == "client_ee_joint_state":
                if target is None or not 0 <= target <= 1:
                    raise ValueError(f"Missing or invalid client gripper state {arm}")
                state[key] = [target]
            else:
                state[key] = [opening]
            record[arm] = dict(native_target=target, measured=opening,
                               measured_minus_target=None if target is None else opening-target)
        obs = public_obs({**raw, "state": state})
        self.opening_log.append(record)
        return obs

    def opening_report(self):
        return dict(
            feedback=self.feedback,
            native_target="get_obs().state.<arm>_ee_joint_state (prev_control in d419d61)",
            measured="dev-v3.proprio()[arm].opening (encoder[0] / gripper_scale[1], clipped 0..1)",
            unit="normalized opening, positive delta means measured is larger than native",
            records=self.opening_log,
        )

    def schema(self):
        """Shapes only. A zero-action preflight without reward or task metadata."""
        return dict(
            state={k: len(v) for k, v in self.native_obs["state"].items()},
            vision={k: {f: list(np.shape(v)) for f, v in cam.items() if f != "shape"}
                    for k, cam in self.native_obs["vision"].items()},
        )

    def ended(self):
        return bool(self._failed or self._scored or self._adapter._env is not self._native
                    or self._native.end_flag[0] or self._adapter.steps >= self.max_steps)

    def step_joint(self, action):
        self._check()
        if self.ended():
            raise RuntimeError("RoboDojo episode ended")
        cmd = _values(action, _ACTION, action=True)
        self._failed = True
        with rb._working_dir(self._adapter.root):
            self._native.take_action(cmd)
        if int(self._native.take_action_cnt[0]) != self._adapter.steps + 1:
            raise RuntimeError("Expected exactly one native action")
        self._adapter.steps += 1
        self._adapter._grips.update({a: cmd[a + "_ee_joint_state"][0] for a in _ARMS})
        # Preserve the final feedback even when take_action set end_flag.
        self._failed = False
        try:
            self._check()
            self.native_obs = self._observe()
        except BaseException:
            self._failed = True
            raise
        return self.native_obs

    def verdict(self):
        self._check()
        self._scored = True
        # The adapter performs the native final check for an early policy stop.
        result = self._adapter.result()
        if self._opening_path is not None:
            with self._opening_path.open("x", encoding="utf8") as f:
                json.dump(self.opening_report(), f, allow_nan=False, separators=(",", ":"))
        return bool(result["success"])

    def start(self, out_dir, *, max_calls=32, timeout_s=120., segmenter=None):
        from .session import start_rgbd

        self._check()
        if self._started or self.ended() or self._adapter.steps:
            raise RuntimeError("One fresh session per reset")
        self._started = True
        self._opening_path = Path(out_dir).resolve() / "openings.json"
        if self._opening_path.exists():
            raise FileExistsError(self._opening_path)
        return start_rgbd(self.native_obs, self.step_joint, self.verdict, out_dir,
                          max_steps=self.max_steps, ended=self.ended, max_calls=max_calls,
                          timeout_s=timeout_s, segmenter=segmenter)
