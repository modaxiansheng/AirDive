"""CPU-only feedback fixtures. No task assets, simulator, layout, score or reward."""
import unittest
from types import SimpleNamespace as NS
import tempfile

import numpy as np
import pytest
pytest.importorskip("pyrualean")

from airdive_lean.session import start_rgbd
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.robodojo_native import NativeToolkit
from airdive_lean.swap import Decline, SwapPolicy, axes, plan, verify, wrap


TEXT = "Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations."
LEFT = (-.061, -.184)
RIGHT = (.061, -.184)
RED, BLUE = (200, 35, 45), (30, 60, 228)


def frame(left=LEFT, right=RIGHT, a=0., b=15., *, rectangle=False, text=TEXT, obstructed=False):
    h, w, f = 366, 410, 452.
    table, height, dz = .765, .625, .026
    rgb = np.full((h, w, 3), 160, np.uint8)
    d = np.full((h, w), height, np.float32)
    k = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1.]])
    t = np.diag([1., -1., -1., 1.])
    t[:3, 3] = [0., -.187, table+height]
    v, u = np.indices(d.shape)
    x = t[0, 3]+(u-w/2)*(height-dz)/f
    y = t[1, 3]-(v-h/2)*(height-dz)/f
    if obstructed:
        d[:,:] = np.nan
        d[100:180, :] = height
    for center, angle, color in [(left, a, RED), (right, b, BLUE)]:
        if center is None:
            continue
        xx, yy = np.moveaxis(np.stack([x-center[0], y-center[1]], axis=-1) @ axes(angle), -1, 0)
        hit = (np.abs(xx) <= .036) & (np.abs(yy) <= .037)
        if not rectangle:
            hit &= (np.abs(xx) <= .012) | (yy >= .015)
        d[hit] = height-dz
        rgb[hit] = color
    arms = {a: NS(xyz=np.array([p, -.3, .96]), opening=1.) for p, a in [(-.3, "left"), (.3, "right")]}
    return NS(instruction=text, camera=NS(K=k, T=t, depth=d, rgb=rgb), table_z=table, arms=arms)


class TestSwap(unittest.TestCase):
    def test_directed_geometry_sweep(self):
        for angle in range(-180, 180, 15):
            with self.subTest(angle=angle):
                a, b, tmp = plan(frame(a=angle, b=angle-65))
                self.assertLess(abs(wrap(a.yaw-angle)), 3.)
                self.assertLess(abs(wrap(b.yaw-angle+65)), 3.)
                self.assertLess(abs(a.stem-.024), .004)
                self.assertAlmostEqual(tmp.yaw,b.yaw)
                self.assertLess(np.linalg.norm(np.subtract(a.center, LEFT)), .002)
                self.assertGreater(np.linalg.norm(np.subtract(a.center, tmp.center)), .1)
                self.assertGreater(np.linalg.norm(np.subtract(b.center, tmp.center)), .1)

    def test_reject_ambiguous_or_unsafe(self):
        cases = [frame(left=None), frame(rectangle=True), frame(text="Stack two objects."),
                 frame(obstructed=True), frame(right=(0., -.184))]
        for obs in cases:
            with self.assertRaises(Decline):
                plan(obs)
            p = SwapPolicy(lambda: obs)
            self.assertEqual(p({"last": None})["op"], "stop")
            self.assertEqual(p.count, 0)

    def test_pose_identity_checks(self):
        a, b, _ = plan(frame())
        shifted_a, shifted_b, _ = plan(frame(a=180.))
        with self.assertRaises(Decline):
            verify((shifted_a, shifted_b), [(a, a), (b, b)])
        with self.assertRaises(Decline):
            verify((a, b), [(a, b), (b, a)])

    def test_finger_symmetry_and_loss(self):
        obs = frame(a=15)
        p = SwapPolicy(lambda: obs)
        self.assertEqual(p(dict(last=None))["op"], "move_pose")
        self.assertEqual(p(dict(last=dict(reached=True)))["op"], "move_pose")
        self.assertEqual(p(dict(last=dict(reached=True, yaw=-165.)))["op"], "grip")
        obs.arms["left"].opening = .21
        lift = p(dict(last=dict(holding=True, width_m=.023)))
        self.assertEqual(lift["yaw"], -165.)
        obs.arms["left"].opening = 0.
        self.assertEqual(p(dict(last=dict(reached=True)))["op"], "stop")
        self.assertIn("opening changed", p.reason)

    def test_contact_mismatch_retracts_without_transfer(self):
        obs = frame()
        p = SwapPolicy(lambda: obs)
        p(dict(last=None))
        p(dict(last=dict(reached=True)))
        p(dict(last=dict(reached=True, yaw=0.)))
        cmd = p(dict(last=dict(holding=True, width_m=.07)))
        self.assertEqual(cmd["op"], "grip")
        self.assertEqual(cmd["gripper"], -1)
        self.assertEqual(p(dict(last=dict(opening=1.)))["op"], "move_pose")
        self.assertEqual(p(dict(last=dict(reached=True)))["op"], "home")
        self.assertEqual(p(dict(last=dict(reached=True)))["op"], "stop")
        self.assertEqual(p.count, 0)


class ScriptedReadings:
    """Replays four prepared frames. It has no object physics or success signal."""
    def __init__(self, advance):
        a, b, buf = plan(frame())
        self.frames = [frame(), frame(left=buf.center, a=15), frame(left=buf.center, right=LEFT, a=15, b=0),
                       frame(left=RIGHT, right=LEFT, a=15, b=0)]
        self.advance = advance
        self.i, self.steps = 0, 0
        self.q = {a+"_arm_joint_state": [0.]*6 for a in kin.ARMS}
        self.q.update({a+"_ee_joint_state": [1.] for a in kin.ARMS})

    def native(self):
        obs = self.frames[self.i]
        c = obs.camera
        state = self.q.copy()
        for arm in kin.ARMS:
            m = kin.fk(arm, self.q[arm+"_arm_joint_state"])
            state[arm+"_ee_pose"] = [*m[:3, 3], *kin.quat_wxyz(m[:3, :3])]
        return dict(state=state, vision=dict(cam_head=dict(color=c.rgb, depth=c.depth, intrinsic_matrix=c.K,
                        extrinsic_matrix=c.T @ np.diag([1., -1., -1., 1.]))), instruction=TEXT)

    def read(self):
        obs = self.frames[self.i]
        for arm in kin.ARMS:
            obs.arms[arm].opening = self.q[arm+"_ee_joint_state"][0]
        return obs

    def step(self, command):
        self.steps += 1
        self.q = command.copy()
        for a in kin.ARMS:
            key = a + "_ee_joint_state"
            self.q[key] = [max(command[key][0], .2)]
        return self.native()


class TestSession(unittest.TestCase):
    def test_lean_tools_with_scripted_frames(self):
        for advance in (True, False):
            readings = ScriptedReadings(advance)
            commands = []
            p = SwapPolicy(readings.read)
            def decide(view):
                if advance and commands and commands[-1]["op"] == "home":
                    readings.i += 1
                cmd = p(view)
                commands.append(cmd)
                return cmd
            with tempfile.TemporaryDirectory() as tmp:
                s = start_rgbd(readings.native(), readings.step, None, tmp, max_steps=400, max_calls=35)
                self.assertIs(type(s.toolkit), NativeToolkit)
                out = s.run(decide)
                self.assertNotIn("success", out)
                self.assertEqual(readings.steps, out["steps"])
                self.assertEqual(p.count, 3 if advance else 0, (p.reason, commands[-2:], out["ledger"][-2:]))
                self.assertEqual(len(commands), 28 if advance else 10)
                if not advance:
                    self.assertIn("not verified", p.reason)
                else:
                    for i, dst in enumerate((plan(frame())[2], plan(frame())[0], plan(frame())[1])):
                        target = commands[9*i+5]
                        self.assertEqual(target["op"], "move_pose")
                        np.testing.assert_allclose(target["xyz"][:2], dst.grasp(dst), atol=.002)
