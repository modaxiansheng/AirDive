"""Shared by lid.py and pour.py: full wrist attitudes, a kinematic path check, measured moves, the record.

Inputs: RGB-D, calibration, measured arm state, sentence, public robot files. A chain that passes here is reachable
in the arm model. That says nothing about grip, friction or contact.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import re
import traceback

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from airdive.adapters import robotwin
from airdive.api import Target
from airdive.geometry import crop
from airdive.planner import PlanningError

PAD = robotwin._PAD
HANDS = ("left", "right")
OPEN = .045                         # travel of one finger; measured opening 1 is a gap of twice this
UP = np.array([0., 0., 1.])
_robot = None


def need(ok, reason):
    if not ok:
        raise PlanningError(reason)


def words(text):
    return " ".join(re.findall(r"[a-z]+", re.sub(r"[<>]", "", text.lower())))


def named_arm(text):
    found = set(re.findall(r"\b(left|right) (?:hand|arm|gripper)\b", words(text)))
    return next(iter(found)) if len(found) == 1 else None


def robot():
    """One arm model per process. Call it before the episode, like the other geometry loaders."""
    global _robot
    if _robot is None:
        from reach.kin import Robot
        _robot = Robot()
    return _robot


@dataclass
class Posed(Target):
    rot: np.ndarray | None = None   # gripper axes in world: x approach, y jaw, z = x cross y


def action(base):
    """Adapter action for a full attitude. Every other target goes through the installed function untouched."""
    def act(target, poses, openings):
        if getattr(target, "rot", None) is None:
            return base(target, poses, openings)
        pose = np.asarray(poses[target.arm], float)
        now = Rotation.from_quat(np.roll(pose[3:7], -1))
        start = robotwin._pinch(pose)
        delta = np.asarray(target.xyz, float)-start
        turn = (Rotation.from_matrix(target.rot)*now.inv()).as_rotvec()
        # 0.15 m is the adapter's own limit per command; the turn is limited so that the pinch path stays near a line.
        part = min(1., .15/max(1e-9, np.linalg.norm(delta)), .7/max(1e-9, np.linalg.norm(turn)))
        rot = Rotation.from_rotvec(turn*part)*now
        flange = start+delta*part-PAD*rot.as_matrix()[:, 0]
        cmd = {k: np.r_[poses[k], openings[k]] for k in robotwin._ARMS}
        cmd[target.arm] = np.r_[flange, np.roll(rot.as_quat(), 1), np.clip(target.opening, 0., 1.)]
        return np.concatenate([cmd[k] for k in robotwin._ARMS])
    return act


def axes(approach, jaw):
    x = np.asarray(approach, float)/np.linalg.norm(approach)
    y = np.asarray(jaw, float)-np.dot(jaw, x)*x
    y = y/np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def command(gap):
    """Opening command that leaves this distance between the pads (adapter scale -0.01 .. 0.045 m per finger)."""
    return float(np.clip((gap/2+.01)/.055, 0., 1.))


def body(gap):
    """Outline points of the two fingers and the palm about the pinch point, from link7.STL and link8.STL."""
    rows = []
    for x, out, side in ((.008, .003, .005), (-.007, .003, .010), (-.028, .013, .018), (-.048, .023, .016), (-.063, .037, .031), (-.078, .037, .031)):
        rows += [(x, s*(gap/2+out), l) for s in (-1, 1) for l in (-side, side)]
    rows += [(x, y, z) for x in (-.095, -.115) for y in (-.035, .035) for z in (-.035, .035)]
    return np.array(rows)


def pixel(camera, x):
    """World points to image coordinates."""
    cam = np.linalg.inv(camera.T)
    v = np.asarray(x, float) @ cam[:3, :3].T+cam[:3, 3]
    return ((v/v[:, 2:]) @ camera.K.T)[:, :2]


def cloud(obs):
    pts, ok = crop(obs.camera, (0, 0, 1000, 1000))
    return pts, ok


def own_hands(obs, p):
    """Pixels of the robot's own hands: near the measured pinch point and not below the finger tips."""
    m = np.zeros(p.shape[:2], bool)
    for a in obs.arms.values():
        m |= (np.linalg.norm(p-a.xyz, axis=2) < .25) & (p[..., 2] > a.xyz[2]-.03)
    return m


def slerp(Ra, Rb, t):
    d = (Rotation.from_matrix(Rb)*Rotation.from_matrix(Ra).inv()).as_rotvec()
    return (Rotation.from_rotvec(np.asarray(t)[:, None]*d)*Rotation.from_matrix(Ra)).as_matrix()


def line(pa, Ra, pb, Rb):
    """Poses the adapter passes through, the start excluded."""
    ang = np.linalg.norm((Rotation.from_matrix(Rb)*Rotation.from_matrix(Ra).inv()).as_rotvec())
    n = max(1, int(np.ceil(max(np.linalg.norm(np.subtract(pb, pa))/.10, ang/.45))))
    t = np.arange(1, n+1)/n
    return np.asarray(pa)+t[:, None]*np.subtract(pb, pa), slerp(Ra, Rb, t)


def solve(hand, P, R, table_z, margin=.002, free=.02):
    """Exact joint solutions. Links behind the hand must also stay above the table."""
    h = robot().hands[hand]
    P, R = np.asarray(P, float).reshape(-1, 3), np.asarray(R, float).reshape(-1, 3, 3)
    q, ok, gap = h.ik(P, R)
    good = ok & (gap > margin)
    i = np.argwhere(good)
    if len(i):
        ball = h.balls(*h.frames(q[good]))
        # Sphere bottoms of the moving links up to the wrist. Link 0 is the fixed base, which stands below the table top.
        m = (h.ball_i >= 2) & (h.ball_i <= 5)
        good[i[:, 0], i[:, 1]] = (ball[:, m, 2]-h.ball_r[m]).min(1) > table_z+free
    return q, good


def path(q, good, start=None, jump=1.3):
    """Smoothest sequence of joint solutions, or None. A jump limit keeps the arm in one configuration family."""
    if not good.any(1).all():
        return None
    wrap = lambda a: (a+np.pi) % (2*np.pi)-np.pi
    cost = np.where(good[0], 0., np.inf)
    if start is not None:
        cost = cost+np.abs(wrap(q[0]-start)).max(1)*.1
    back = []
    for a, b, g in zip(q, q[1:], good[1:]):
        step = np.abs(wrap(b[None]-a[:, None])).max(-1)
        step = np.where(step > jump, np.inf, step)
        total = cost[:, None]+step**2
        back.append(total.argmin(0))
        cost = np.where(g, total.min(0), np.inf)
        if not np.isfinite(cost).any():
            return None
    k = int(cost.argmin())
    value, order = float(cost[k]), [k]
    for b in reversed(back):
        order.append(int(b[order[-1]]))
    return value, order[::-1]


def clear(P, R, outline, tree, gap):
    """Smallest distance from the gripper outline to scene points along the poses."""
    if tree is None:
        return np.inf
    x = np.einsum("nij,bj->nbi", np.asarray(R), outline)+np.asarray(P)[:, None]
    return float(tree.query(x.reshape(-1, 3))[0].min())-gap


class Mover:
    """Sends poses, reads the measured pose back and writes the same log entries as twin_eval.Feedback."""
    def __init__(self, env, tracked):
        self.env, self.tracked, self.log, self.done, self.native = env, tracked, [], False, False

    def state(self, arm):
        pose = np.asarray(self.env._env.get_arm_pose(arm), float)
        return robotwin._pinch(pose), Rotation.from_quat(np.roll(pose[3:7], -1)).as_matrix(), float(self.env.proprio()[arm].opening)

    def go(self, arm, xyz, rot, opening, phase, tolerance=.008, dwell=1, tries=6, allow=.02):
        """Returns the measured opening. Raises when the arm stops short, before anything else is commanded."""
        if self.done:
            return None
        need(self.env.steps < self.env.max_steps, "no steps left")
        xyz, rot = np.asarray(xyz, float), np.asarray(rot, float)
        t0 = perf_counter()
        entry = dict(phase=phase, arm=arm, xyz=xyz.tolist(), opening=float(opening), yaw=float(np.arctan2(rot[1, 1], rot[0, 1])),
                     approach=rot[:, 0].tolist(), at_step=self.env.steps, start_ms=(t0-self.tracked.start)*1000)
        self.log.append(entry)
        last = np.inf
        for i in range(tries):
            self.native = True      # an error from here on belongs to the simulator and must reach the runner
            self.done = bool(self.tracked.step(Posed(arm, xyz, float(opening), entry["yaw"], rot)))
            self.native = False
            p, r, width = self.state(arm)
            err = float(np.linalg.norm(p-xyz))
            ang = float(np.linalg.norm(Rotation.from_matrix(rot@r.T).as_rotvec()))
            now = err+.1*ang
            if self.done or (err <= tolerance and ang <= .06 and i+1 >= dwell) or (i+1 >= dwell and last-now < .002):
                break
            last = now
        entry.update(steps=self.env.steps-entry["at_step"], actual=p.tolist(), aperture=width, error_m=err, error_rad=ang,
                     end_ms=(perf_counter()-self.tracked.start)*1000)
        if not self.done and (err > allow or ang > .20):
            raise PlanningError(f"{phase} stalled, error {err:.3f} m {np.rad2deg(ang):.0f} deg")
        return width


def session(env, obs, instruction, skill, run):
    """Run one skill and return a record with the fields the receipts need. PlanningError ends the attempt, nothing is sent after it."""
    from scripts import motion_eval
    tracked = motion_eval.Measured(env, obs.arms)
    move = Mover(env, tracked)
    detail, plans = {}, []
    with patch.object(robotwin, "_action", action(robotwin._action)):
        try:
            run(move, detail, plans)
        except PlanningError as e:
            detail["refusal"] = str(e)
        except Exception as e:      # own geometry code: stop moving, keep the record, never crash the worker
            if move.native:
                raise
            detail["refusal"], detail["internal"] = "internal error", traceback.format_exc()[-1200:]
    m = tracked.measurement
    return dict(result=env.result(), steps=env.steps, budget=env.max_steps, seconds=perf_counter()-tracked.start, moves=move.log,
                plans=plans, first_move_ms=move.log[0]["start_ms"] if move.log else None, motion=m, first_motion_ms=m["ms"] if m else None,
                terminal_hand_openings={k: float(v.opening) for k, v in env.proprio().items()}, recovery_route="contact:"+skill,
                contact5=dict(skill=skill, module=digest(skill+".py"), shared=digest("contact5.py"), detail=detail))


def digest(name):
    return sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()


def ask(planner, obs, query, plans, tracked, env):
    """One model call. Only the first box is used, never the proposed verb, so an answer without a verb still counts."""
    from dataclasses import asdict
    from airdive.planner import Stream
    from airdive.qwen import boxes
    from scripts import twin_eval as twin
    trace = Stream()
    plan = twin.ground(planner, obs, query, trace)
    box = plan.source if plan else None
    if box is None and trace.text and hasattr(planner, "size"):
        h, w = obs.camera.rgb.shape[:2]
        k = planner.size/max(h, w)
        try:
            box = next(boxes(trace.text, *(max(28, round(v*k/28)*28) for v in (w, h))), None)
        except PlanningError:
            box = None
    d = dict(asdict(trace), instruction=obs.instruction, query=query, at_step=env.steps, source=box, proposed=plan.action if plan else None)
    d["start_ms"] = (d.pop("started")-tracked.start)*1000
    plans.append(d)
    return box


def verify(record, instruction):
    """For the receipt check: this record may only come from the skill its sentence selects."""
    import lid, pour
    c = record["contact5"]
    want = "lid" if lid.select(instruction) else "pour" if pour.select(instruction) else None
    need(want == c["skill"] and record["recovery_route"] == "contact:"+want, "contact route")
    need(c["module"] == digest(want+".py") and c["shared"] == digest("contact5.py"), "contact digest")


def wrap(base):
    """base is the rollout below. Sentences outside the two skills call it with untouched arguments."""
    import lid, pour

    def wrapped(env, obs, planner, mode="stream", max_plans=2, save_frame=None):
        for skill in (lid, pour):
            if skill.select(obs.instruction):
                return skill.rollout(env, obs, planner, mode, max_plans, save_frame)
        return base(env, obs, planner, mode, max_plans, save_frame)
    return wrapped


def install(entry):
    """entry is the module whose rollout is patched, entry676 in rt758merge, before the outer wrappers are built. Loads the arm model before any image exists."""
    robot()
    entry.rollout = wrap(entry.rollout)
    return entry
