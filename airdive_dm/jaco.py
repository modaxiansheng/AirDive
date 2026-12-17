"""A front-camera source proposal and a damped velocity servo for the Jaco."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from airdive.adapters.libero import _support
from airdive.api import Camera, Observation
from airdive.geometry import contact, crop
from airdive.planner import PlanningError


VIEW = "front_close"
SIZE = 336


def observe(physics):
    """Use the native viewpoint with an additional, co-registered metric depth pass."""
    params = dict(camera_id=VIEW, height=SIZE, width=SIZE)
    rgb = np.ascontiguousarray(physics.render(**params))
    depth = np.ascontiguousarray(physics.render(depth=True, **params))
    cid = physics.model.name2id(VIEW, "camera")
    f = SIZE / (2*np.tan(np.deg2rad(physics.model.cam_fovy[cid]) / 2))
    c = (SIZE-1)/2
    K = np.array([[f, 0, c], [0, f, c], [0, 0, 1.]])
    T = np.eye(4)
    T[:3, 3] = physics.data.cam_xpos[cid]
    T[:3, :3] = physics.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1., -1., -1.])
    return Camera(rgb, depth, K, T)


@dataclass
class Source:
    top: np.ndarray
    axis: float
    box: tuple
    width: float


def proposals(camera):
    """Locate isolated supported components, keeping the elevation in world units."""
    plane = _support(camera)
    points, valid = crop(camera, (0, 0, 1000, 1000))
    h, w = valid.shape
    z = points[:, :, 2] - plane
    mask = valid & (z > .003) & (z < .23)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    found = []
    for k in range(1, count):
        x, y, dx, dy, size = stats[k]
        if size < 28 or x == 0 or y == 0 or x+dx == w or y+dy == h:
            continue
        cloud = points[labels == k]
        low, high = np.quantile(cloud[:, 2], [.02, .99])
        if low > plane+.035 or high > plane+.22 or high < plane+.009:
            continue
        cap = cloud[cloud[:, 2] >= high-.008, :2]
        if len(cap) < 8:
            continue
        center, sizes, angle = cv2.minAreaRect(np.ascontiguousarray(cap, dtype=np.float32))
        if min(sizes) < .01 or max(sizes) > .25:
            continue
        axis = np.deg2rad(angle) + (np.pi/2 if sizes[0] > sizes[1] else 0.)
        bounds = np.array([x, y, x+dx, y+dy]) * 1000 / [w, h, w, h]
        found.append(Source(np.r_[center, high], float(axis), tuple(bounds.tolist()), min(sizes)))
    return plane, found


def select(found, box, camera, plane):
    """Validate or resolve the source against the model before descending."""
    if box is None:
        return None
    if not found:
        try:
            c = contact(Observation("", camera, {}, plane), box)
        except PlanningError:
            return None
        if .008 < c.top - plane < .23:
            return Source(np.r_[c.xyz[:2], c.top], c.yaw + np.pi/2, tuple(box), c.span)
        return None
    a = np.array(box)
    def score(source):
        b = np.array(source.box)
        overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
        area = np.prod(np.maximum(overlap, 0))
        return area / (np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - area)
    best = max(found, key=score)
    return best if score(best) > 0 else None


def velocity(jac, offset, rotation, limits):
    """Regularized least squares in metres, with bounded angular and joint rates."""
    if not np.isfinite(np.r_[offset, rotation, jac.ravel()]).all():
        raise PlanningError("Non-finite proprioception")
    linear = offset * min(6., .24/max(1e-9, np.linalg.norm(offset)))
    angular = rotation * min(3., 1.2/max(1e-9, np.linalg.norm(rotation)))
    scale = np.array([1., 1., 1., .07, .07, .07])
    A = scale[:, None] * jac
    rates = np.linalg.solve(A.T @ A + .017**2 * np.eye(A.shape[1]),
                            A.T @ (scale * np.r_[linear, angular]))
    return rates / max(1., np.max(np.abs(rates)/limits))


class Jaco:
    """Read only the hand site, finger joints and the arm's Jacobian columns."""
    def __init__(self, env):
        from dm_control.mujoco.wrapper import mjbindings
        self.mj = mjbindings.mjlib
        p = self.physics = env.physics
        arm, hand = env.task.arm, env.task.hand
        self.tcp = int(p.bind(hand.tool_center_point).element_id)
        self.dofs = p.model.jnt_dofadr[p.bind(arm.joints).element_id]
        self.arm_idx = p.bind(arm.actuators).element_id
        self.finger_idx = p.bind(hand.actuators).element_id
        self.fingers = p.bind(hand.joints)
        self.spec = env.action_spec()
        self.jac = np.empty((6, p.model.nv))
        self.initial = self.orientation().copy()
        if len(self.dofs) != 6 or len(self.finger_idx) != 3:
            raise ValueError("Expected six arm velocities and three fingers")

    def position(self):
        return self.physics.data.site_xpos[self.tcp].copy()

    def orientation(self):
        return self.physics.data.site_xmat[self.tcp].reshape(3, 3)

    def command(self, goal, axis, close):
        p = self.physics
        self.mj.mj_jacSite(p.model.ptr, p.data.ptr, self.jac[:3], self.jac[3:], self.tcp)
        start = np.arctan2(self.initial[1, 0], self.initial[0, 0])
        delta = (axis-start + np.pi/2) % np.pi - np.pi/2
        desired = Rotation.from_euler("z", delta).as_matrix() @ self.initial
        error = Rotation.from_matrix(desired @ self.orientation().T).as_rotvec()
        action = np.zeros(self.spec.shape, self.spec.dtype)
        action[self.arm_idx] = velocity(self.jac[:, self.dofs], goal-self.position(), error,
                                        self.spec.maximum[self.arm_idx])
        target = self.fingers.range[:, int(close)]
        action[self.finger_idx] = 6. * (target - self.fingers.qpos)
        return np.clip(action, self.spec.minimum, self.spec.maximum)
