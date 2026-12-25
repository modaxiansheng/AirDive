"""Use measured camera depth when available, and the native RGB estimator otherwise.
No simulator internals, privileged object poses or stored benchmark observations.
"""
from dataclasses import replace
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean.robodojo import RobodojoRobot
from pyrualean.hosts import robodojo_kinematics as kin


import math
import numpy as np
from pyrualean.hosts.robodojo_sight import wrist_view


def _motion(a, b):
    d = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    cosine = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.) * .5
    return d, math.degrees(math.acos(float(np.clip(cosine, -1., 1.))))


def _matrix(packet, name, shape):
    a = np.asarray(packet.get(name))
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("invalid wrist data")
    return a.astype(float, copy=False)


def _wrist_sample(snapshot, camera):
    # Both calibration and measured link pose belong to this exact public observation.
    obs = snapshot["state"]
    cam = obs["cameras"][camera]
    if cam.get("has_depth") is not False:
        return None
    ee = _matrix(obs["state"], ("left" if camera == "cam_left_wrist" else "right") + "_ee_pose", (7,))
    if not .98 <= np.linalg.norm(ee[3:]) <= 1.02:
        return None
    K = _matrix(cam, "intrinsic_matrix", (3, 3))
    E = _matrix(cam, "extrinsic_matrix", (4, 4))
    R = E[:3, :3]
    if (not np.allclose(E[3], (0., 0., 0., 1.), atol=1.e-5, rtol=0.)
            or not np.allclose(R.T @ R, np.eye(3), atol=1.e-4, rtol=0.)
            or not .9999 <= np.linalg.det(R) <= 1.0001):
        return None
    model = wrist_view(ee)
    if (tuple(cam.get("shape", ())[:2]) != tuple(model.shape)
            or not np.allclose(K[2], (0., 0., 1.), atol=1.e-5, rtol=0.)
            or abs(K[0, 1]) > .01 or abs(K[1, 0]) > .01
            or abs(K[0, 0] - model.fx) > 0.02 * model.fx
            or abs(K[1, 1] - model.fy) > 0.02 * model.fy
            or abs(K[0, 2] - model.cx) > 3. or abs(K[1, 2] - model.cy) > 3.):
        return None
    return ee[:3], K, E, model.pose


def _stationary_wrist(camera, requested, reset, current):
    if camera not in ("cam_left_wrist", "cam_right_wrist"):
        return None
    if (reset.get("step") != 0 or type(current.get("step")) is not int
            or current["step"] <= 0 or (requested >= 0 and current["step"] != requested)):
        return None
    try:
        first = _wrist_sample(reset, camera)
        latest = _wrist_sample(current, camera)
        if first is None or latest is None:
            return None
        p0, k0, e0, sdk0 = first
        pt, kt, et, sdkt = latest
        if not np.allclose(kt, k0, atol=.05, rtol=0.):
            return None
        start_m, start_angle = _motion(e0, sdk0)
        drift, drift_angle = _motion(et, e0)
        if start_m > .004 or start_angle > 1. or drift > .0005 or drift_angle > .1:
            return None
        # Rigid mounting means the link and camera share the same rotation delta.
        moved, rotation = _motion(sdkt, sdk0)
        mismatch, mismatch_angle = _motion(et, sdkt)
        if ((np.linalg.norm(pt - p0) < .04 and rotation < 8.)
                or (moved < .04 and rotation < 8.)
                or (mismatch < .03 and mismatch_angle < 6.)):
            return None
        return sdkt.tolist()
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        # Incomplete or incompatible public records do not justify any correction.
        return None


class CalibratedX5(RobodojoOfficialColourRobot):
    def _wrist_event(self, camera, changed):
        pass

    def camera_meta(self,camera='cam_head',*,step=-1):
        if camera in ('cam_left_wrist', 'cam_right_wrist') and int(step) != 0:
            # Same ledgered tool as RobodojoRobot.camera_meta. Resolve historical
            # records in order so the SDK last observation is the requested one.
            start = self._readonly(self.STATE_TOOL, {"step": 0})
            current = self._readonly(self.STATE_TOOL, {"step": int(step)})
            cameras = (current.get("state") or {}).get("cameras") or {}
            packet = dict(cameras.get(camera) or {})
            if packet.get("has_depth") is False:
                pose = _stationary_wrist(camera, int(step), start, current)
                if type(current.get("step")) is int and current["step"] > 0:
                    self._wrist_event(camera, pose is not None)
                if pose is not None:
                    return dict(packet, extrinsic_matrix=pose)
        else:
            packet = RobodojoRobot.camera_meta(self,camera,step=step)
        if packet.get('intrinsic_matrix') is not None and packet.get('extrinsic_matrix') is not None:
            return packet
        return super().camera_meta(camera,step=step)

    def back_project(self,row,col,camera='cam_head'):
        point=super().back_project(row,col,camera)
        # Retain the colour SDK surface field for programs expecting SeenPoint.
        # Use the same table margin as object_geometry; never invent a second view.
        if self.camera_meta(camera).get('has_depth'):
            return replace(point,surface='object' if point.xyz[2]>kin.TABLE_Z+0.004 else 'table')
        return point


def instrument_wrist(robot):
    """One closure per fresh host. No observation, pose, image or per-frame log retained."""
    counts = {"attempts": 0, "left": 0, "right": 0}

    def observe(camera, changed):
        counts["attempts"] += 1
        if changed:
            counts["left" if camera == "cam_left_wrist" else "right"] += 1

    # The policy receives no counter reference and the hook returns no value.
    robot._wrist_event = observe
    return counts.copy
