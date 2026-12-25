"""Batched reachability for the ALOHA AgileX arms used by RoboTwin 2.0.

Inputs are public robot description files only (URDF, curobo collision spheres,
config.yml). Nothing here reads the simulator, a task name or an episode id.

A pose is feasible when an analytic inverse-kinematics branch, refined on the
exact URDF chain, reaches it within 0.5 mm / 0.5 deg and keeps the arm's own
collision spheres apart. This is a kinematic statement. It does not prove that
the native planner finds a trajectory, that a grasp holds, or that the scene is
clear of contact.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HANDS = ("left", "right")
PAD = 0.08457 + (0.056 + 0.071) / 2          # flange to pinch point, as in the adapter
DIGEST = {
    "config.yml": "a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57",
    "urdf/arx5_description_isaac.urdf": "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a",
    "collision_aloha_left.yml": "19e21fbba8b6657ffc6d405ac53b277902ce118821b818aa77aad2e0b0d7f83d",
    "collision_aloha_right.yml": "d22850769a5c28fec35434e12ffb597837853cb4dd916b74969e6e615faf5cdd",
}


def robot_dir():
    """Installed RoboTwin assets when available, otherwise the bundled copy."""
    for key in ("RTROOT", "ROBOTWIN_ROOT"):
        if os.environ.get(key):
            p = Path(os.environ[key]) / "assets/embodiments/aloha-agilex"
            if (p / "config.yml").is_file():
                return p
    return Path(__file__).resolve().parents[1] / "robot/assets/embodiments/aloha-agilex"


def _load(folder, name):
    raw = (folder / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST[name]:
        raise ValueError("robot description differs from the calibrated one: " + name)
    return raw


def _rot(axis, angle):
    """Rotation matrices about x, y or z for an array of angles."""
    c, s, o, e = np.cos(angle), np.sin(angle), np.zeros_like(angle), np.ones_like(angle)
    rows = {0: (e, o, o, o, c, -s, o, s, c), 1: (c, o, s, o, e, o, -s, o, c),
            2: (c, -s, o, s, c, o, o, o, e)}[axis]
    return np.stack(rows, axis=-1).reshape(np.shape(angle) + (3, 3))


def wrap(q):
    return (np.asarray(q) + np.pi) % (2*np.pi) - np.pi


AXES = (2, 1, 1, 1, 2, 0)                   # joint axes of the URDF chain


class Hand:
    def __init__(self, name, folder=None):
        folder = Path(folder) if folder else robot_dir()
        prefix = "fl" if name == "left" else "fr"
        cfg = yaml.safe_load(_load(folder, "config.yml"))
        xml = ET.fromstring(_load(folder, "urdf/arx5_description_isaac.urdf"))
        pose = cfg["robot_pose"][0]
        p, R = np.asarray(pose[:3], float), Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        joints = {j.get("name"): j for j in xml.findall("joint")}

        def origin(j):
            o = j.find("origin")
            f = lambda k: np.array([float(v) for v in o.get(k, "0 0 0").split()])
            return f("xyz"), Rotation.from_euler("xyz", f("rpy")).as_matrix()

        xyz, mat = origin(joints[prefix + "_base_joint"])
        self.base_p, self.base_R = p + R @ xyz, R @ mat
        self.v, self.m, parent = [], [], prefix + "_base_link"
        for i, axis in enumerate(AXES, 1):
            j = joints[f"{prefix}_joint{i}"]
            a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            if j.find("parent").get("link") != parent or not np.array_equal(a, np.eye(3)[axis]):
                raise ValueError("unexpected joint chain")
            parent = j.find("child").get("link")
            v, m = origin(j)
            self.v.append(v)
            self.m.append(m)
        self.v, self.m = np.array(self.v), np.array(self.m)
        # Constants of the closed-form seed (two small fixed CAD rotations are
        # ignored there and recovered by the refinement).
        v = self.v
        path = self.frames(np.zeros((1, 6)))
        self.centre = path[0][0, 0] + [0., 0., v[1, 2]]
        self.seed_R = path[1][0, 0]
        self.side = v[1, 1] + v[2, 1] - v[3, 1] - v[4, 1]
        self.l1, self.l2 = -v[2, 0], np.linalg.norm(v[3, [0, 2]])
        self.bend = np.arctan2(v[3, 2], v[3, 0])
        self.home = path[0][0, -1] + path[1][0, -1][:, 0]*PAD
        self._spheres(folder, name, prefix, joints)

    def _spheres(self, folder, name, prefix, joints):
        cloud = yaml.safe_load(_load(folder, f"collision_aloha_{name}.yml"))["collision_spheres"]
        kin = yaml.safe_load((folder / f"curobo_{name}.yml").read_bytes())["robot_cfg"]["kinematics"]
        ignore = kin["self_collision_ignore"]
        rows = []
        for link in kin["collision_link_names"]:
            pts = np.array([s["center"] for s in cloud[link]], float)
            rad = [s["radius"] for s in cloud[link]]
            if link == prefix + "_base_link":
                idx = 0
            elif link.endswith("_camera") or int(link[-1]) > 6:
                idx = 6
                j = next(q for q in joints.values() if q.find("child").get("link") == link)
                o = j.find("origin")
                f = lambda k: np.array([float(v) for v in o.get(k, "0 0 0").split()])
                if j.get("type") == "prismatic":
                    a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
                    pts = pts + a*kin["lock_joints"][j.get("name")]
                pts = pts @ Rotation.from_euler("xyz", f("rpy")).as_matrix().T + f("xyz")
            else:
                idx = int(link[-1])
            rows += [(link, idx, c, r) for c, r in zip(pts, rad) if r > 0]
        self.links = [r[0] for r in rows]
        self.ball_i = np.array([r[1] for r in rows])
        self.ball_c = np.array([r[2] for r in rows])
        self.ball_r = np.array([r[3] for r in rows])
        self.pairs = np.array([(i, j) for i, a in enumerate(self.links) for j, b in enumerate(self.links)
                               if i < j and a != b and a not in ignore.get(b, ()) and b not in ignore.get(a, ())]).T

    def frames(self, q):
        """World position and rotation of links 1..6 for an (N,6) array."""
        n = len(q)
        p, R = np.broadcast_to(self.base_p, (n, 3)), np.broadcast_to(self.base_R, (n, 3, 3))
        P, M = [], []
        for i, axis in enumerate(AXES):
            p = p + R @ self.v[i]
            R = R @ self.m[i] @ _rot(axis, q[:, i])
            P.append(p)
            M.append(R)
        return np.stack(P, 1), np.stack(M, 1)

    def _seeds(self, pt, rot):
        """(N,8,6) closed-form candidates for wrist pose pt (N,3), rot (N,3,3)."""
        v = self.v
        tgt = self.seed_R.T @ rot
        wrist = (pt - self.centre) @ self.seed_R - v[5, 0]*tgt[:, :, 0]
        rho = np.maximum(np.linalg.norm(wrist[:, :2], axis=1), 1e-9)
        phi = np.arctan2(wrist[:, 1], wrist[:, 0])
        d = np.arcsin(np.clip(self.side/rho, -1., 1.))
        q1 = np.repeat(np.stack([phi-d, phi-np.pi+d], 1), 4, axis=1)
        c, s = np.cos(q1), np.sin(q1)
        t = tgt[:, :, 0]
        ux, uy = c*t[:, None, 0]+s*t[:, None, 1], -s*t[:, None, 0]+c*t[:, None, 1]
        uz = np.broadcast_to(t[:, None, 2], ux.shape)
        sign = np.tile([1., 1., -1., -1.], 2)
        A = np.arctan2(-uz, ux) + np.tile([0., 0., np.pi, np.pi], 2)
        q5 = np.arctan2(-uy, np.hypot(ux, uz)*sign)
        X = c*wrist[:, None, 0]+s*wrist[:, None, 1]-v[1, 0]-v[4, 0]*np.cos(A)
        Y = -wrist[:, None, 2]-v[4, 0]*np.sin(A)
        k = np.clip((X*X+Y*Y-self.l1**2-self.l2**2)/(2*self.l1*self.l2), -1., 1.)
        beta = np.tile([-1., 1.], 4)*np.arccos(k)
        ang = np.arctan2(Y, X)-np.arctan2(self.l2*np.sin(beta), self.l1+self.l2*np.cos(beta))
        q2 = ang-np.pi
        A3 = ang+beta-self.bend
        q3, q4 = q2-A3, A3-A
        part = _rot(2, q1) @ _rot(1, A) @ _rot(2, -q5)
        loc = part.swapaxes(-1, -2) @ tgt[:, None]
        q6 = np.arctan2(loc[..., 2, 1], loc[..., 1, 1])
        far = (X*X+Y*Y > (self.l1+self.l2+.03)**2) | (X*X+Y*Y < (abs(self.l1-self.l2)-.03)**2)
        return wrap(np.stack([q1, q2, q3, q4, q5, q6], -1)), far

    def ik(self, tcp, rot, iters=8):
        """Solve N poses. Returns q (N,8,6), exact (N,8) and sphere gap (N,8) in metres."""
        tcp, rot = np.atleast_2d(np.asarray(tcp, float)), np.asarray(rot, float).reshape(-1, 3, 3)
        flange = tcp - PAD*rot[:, :, 0]
        n = len(tcp)
        q, far = self._seeds(flange, rot)
        q, far = q.reshape(-1, 6), far.ravel()
        pt, R0 = np.repeat(flange, 8, axis=0), np.repeat(rot, 8, axis=0)
        alive = np.flatnonzero(~far)      # links cannot span the distance, with 30 mm to spare
        for _ in range(iters):
            if not len(alive):
                break
            P, M = self.frames(q[alive])
            p, R = P[:, -1], M[:, -1]
            loss = np.c_[pt[alive]-p, (R0[alive]-R).reshape(len(alive), 9)*.1]
            go = np.abs(loss).max(1) > 1e-7
            if not go.any():
                break
            alive, P, M, p, R, loss = alive[go], P[go], M[go], p[go], R[go], loss[go]
            a = np.stack([M[:, i, :, x] for i, x in enumerate(AXES)], 1)
            D1 = np.cross(a, p[:, None]-P)
            D2 = np.cross(a[:, :, None, :], R.swapaxes(1, 2)[:, None]).swapaxes(-2, -1).reshape(len(alive), 6, 9)
            D = np.concatenate([D1, D2*.1], -1)
            step = np.linalg.solve(D @ D.swapaxes(1, 2)+np.eye(6)*1e-9, D @ loss[..., None])[..., 0]
            q[alive] = wrap(q[alive]+step/np.maximum(1., np.linalg.norm(step, axis=1, keepdims=True)/.45))
        P, M = self.frames(q)
        pos = np.linalg.norm(P[:, -1]-pt, axis=1)
        ang = np.arccos(np.clip((np.einsum("nij,nij->n", M[:, -1], R0)-1)/2, -1., 1.))
        ok = (pos < 5e-4) & (ang < np.deg2rad(.5))
        gap = np.full(len(q), -1.)
        if ok.any():
            gap[ok] = self.gap(P[ok], M[ok])
        return q.reshape(n, 8, 6), ok.reshape(n, 8), gap.reshape(n, 8)

    def balls(self, P, M):
        n = len(P)
        allP = np.concatenate([np.broadcast_to(self.base_p, (n, 1, 3)), P], 1)
        allM = np.concatenate([np.broadcast_to(self.base_R, (n, 1, 3, 3)), M], 1)
        return allP[:, self.ball_i]+np.einsum("nbij,bj->nbi", allM[:, self.ball_i], self.ball_c)

    def gap(self, P, M, block=48):
        i, j = self.pairs
        rad, out = self.ball_r[i]+self.ball_r[j], np.empty(len(P))
        for k in range(0, len(P), block):       # small blocks stay in cache
            x = self.balls(P[k:k+block], M[k:k+block])
            d = x[:, i]-x[:, j]
            out[k:k+block] = (np.sqrt(np.einsum("npi,npi->np", d, d))-rad).min(1)
        return out


def attitude(yaw, lean=0., azimuth=0.):
    """Gripper rotation used by the adapter: downward, turned by yaw, inclined by lean.

    ``azimuth`` is the horizontal direction towards which the fingers point when
    leaning, exactly as ``Reach.direction`` in scripts.twin_eval.
    """
    yaw, lean, azimuth = np.broadcast_arrays(*(np.asarray(v, float) for v in (yaw, lean, azimuth)))
    down = Rotation.from_euler("ZY", np.stack([yaw.ravel(), np.full(yaw.size, np.pi/2)], 1)).as_matrix()
    axis = np.stack([np.sin(azimuth.ravel()), -np.cos(azimuth.ravel()), np.zeros(yaw.size)], 1)
    tilt = Rotation.from_rotvec(axis*lean.ravel()[:, None]).as_matrix()
    return (tilt @ down).reshape(yaw.shape+(3, 3))


class Robot:
    def __init__(self, folder=None):
        self.hands = {h: Hand(h, folder) for h in HANDS}

    def feasible(self, hand, tcp, yaw, lean=0., azimuth=0., margin=0.):
        """For N poses: (N,2,8) branch validity for the two equivalent half-turn grasps, and gaps."""
        tcp = np.atleast_2d(np.asarray(tcp, float))
        n = len(tcp)
        yaw, lean, azimuth = (np.broadcast_to(np.asarray(v, float), (n,)) for v in (yaw, lean, azimuth))
        R = np.stack([attitude(yaw, lean, azimuth), attitude(yaw+np.pi, lean, azimuth)], 1)
        q, ok, gap = self.hands[hand].ik(np.repeat(tcp, 2, axis=0), R.reshape(-1, 3, 3))
        ok, gap = ok.reshape(n, 2, 8), gap.reshape(n, 2, 8)
        return ok & (gap > margin), np.where(ok, gap, -1.), q.reshape(n, 2, 8, 6)
