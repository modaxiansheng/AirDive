"""Synthetic button feedback and native tool wiring, without simulator assets."""
import tempfile
import unittest
from types import SimpleNamespace as NS

import numpy as np

from airdive_lean.regions import Decline
from airdive_lean.press import press_once


class TestPress(unittest.TestCase):
    def setUp(self):
        self.cap = [.08, -.2, .812]
        self.table = .765
        self.calls, self.events = [], []

    def run_case(self, *, error="", arm=None):
        hand = NS(xyz=np.zeros(3), opening=0.)
        def observe():
            return NS(arms={"left": hand, "right": hand})
        def record(kind, **detail):
            self.events.append((kind, detail))
        program = press_once(observe, record, self.table, self.cap, arm)
        result = None
        while True:
            try:
                cmd = program.send(result)
            except StopIteration:
                return
            self.calls.append(cmd)
            result = dict(arm=cmd["arm"], reached=True, yaw=180., blocked=False, steps_used=2,
                          path="line", orientation_error_deg=0.)
            if cmd["op"] == "grip":
                hand.opening = float(cmd["gripper"] == -1)
            if cmd["op"] != "move_pose":
                continue
            hand.xyz = np.array(cmd["xyz"])
            z = hand.xyz[2]-self.cap[2]
            if error == "approach" and len(self.calls) == 1:
                result["blocked"] = True
            if z < .015:
                if error == "ik":
                    result["ik_error"] = "no IK"
                if error == "drift":
                    hand.xyz[0] += .015
                if error == "spread":
                    hand.opening = .24
                if error == "bad encoder":
                    hand.opening = float("nan")
                if error == "early" or (z < -.005 and error != "free"):
                    hand.xyz[2] += .002
                    result.update(blocked=True, reached=False)
            elif error == "release" and len(self.events):
                hand.opening = .30

    def test_one_stroke_each_arm(self):
        for x, side in [(-.08,"left"),(.08,"right")]:
            self.setUp()
            self.cap[0] = x
            self.run_case()
            self.assertTrue(all(cmd["arm"] == side for cmd in self.calls))
            self.assertEqual(self.calls[-1]["op"], "home")
            self.assertLessEqual(len(self.calls), 14)
            samples = [d for k, d in self.events if k == "press_sample"]
            self.assertTrue(samples[-1]["blocked"])
            self.assertEqual(len(self.events), len(samples)+1)
            self.assertTrue(all(b["target"] < a["target"] for a,b in zip(samples,samples[1:])))
            self.assertTrue(all(m["yaw"] == 180. for m in self.calls[1:] if m["op"]=="move_pose"))

    def test_explicit_arm_and_bounded_depth(self):
        self.cap[2] = self.table + .021
        self.run_case(error="free", arm="left")
        self.assertTrue(all(m["arm"]=="left" for m in self.calls))
        self.assertAlmostEqual(min(m["xyz"][2] for m in self.calls if "xyz" in m), self.table+.016)

    def test_unsafe_input_no_motion(self):
        for cap in ([.08, -.2, .77], [.08, np.nan, .82]):
            self.cap = cap
            with self.assertRaises(Decline):
                self.run_case()
            self.assertEqual(self.calls, [])

    def test_abnormal_motion_never_retries(self):
        for error in ("drift", "spread", "ik", "approach", "early", "bad encoder", "release"):
            self.setUp()
            with self.subTest(error=error), self.assertRaises(Decline):
                self.run_case(error=error)
            down = [m for m in self.calls if "xyz" in m and m["xyz"][2] < self.cap[2]+.015]
            if error != "release":
                self.assertLessEqual(len(down), 1)


class TestHost(unittest.TestCase):
    def test_lean_tool_feedback(self):
        try:
            from pyrualean.hosts import robodojo_kinematics as kin
        except ImportError:
            self.skipTest("Requires PyRUA-Lean")
        from airdive_lean.session import start_rgbd
        for x in (-.10, .10):
            q = {arm+"_arm_joint_state": [0.]*6 for arm in kin.ARMS}
            q.update({arm+"_ee_joint_state": [1.] for arm in kin.ARMS})
            def fk(arm):
                return kin.fk(arm, q[arm+"_arm_joint_state"])
            def native():
                camera = dict(color=np.zeros((10,10,3),np.uint8), depth=np.ones((10,10)),
                              intrinsic_matrix=np.eye(3), extrinsic_matrix=np.eye(4))
                state = q.copy()
                for a in kin.ARMS:
                    m = fk(a)
                    state[a+"_ee_pose"] = [*m[:3, 3], *kin.quat_wxyz(m[:3, :3])]
                return dict(state=state, vision=dict(cam_head=camera), instruction="Press once.")
            def step(command):
                q.update(command)
                return native()
            def read():
                return NS(arms={a:NS(xyz=kin.tcp(fk(a)), opening=q[a+"_ee_joint_state"][0])
                                for a in kin.ARMS})
            actions = []
            program = press_once(read, lambda *a, **kw: None, .765, [x, -.17, .815])
            def decide(view):
                try:
                    msg = program.send(view["last"])
                except StopIteration:
                    return dict(op="stop")
                actions.append(msg)
                return msg
            with tempfile.TemporaryDirectory() as out:
                s = start_rgbd(native(), step, None, out, max_steps=160, max_calls=20)
                report = s.run(decide)
                self.assertEqual(actions[-1]["op"], "home")
                self.assertLessEqual(len(actions), 14)
                self.assertNotIn("success", report)
