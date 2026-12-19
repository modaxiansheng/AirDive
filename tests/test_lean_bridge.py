"""Real adapter, PyRUA-Lean tools and lean_rgbd with an in-memory simulator double."""
import json
import os
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
pytest.importorskip("pyrualean")

from airdive.adapters import robodojo as rb
from airdive_lean.bridge import NativeBridge, public_obs
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.robodojo_native import NativeToolkit


def action():
    cmd = {a + "_arm_joint_state": [0.] * 6 for a in ("left", "right")}
    return {**cmd, "left_ee_joint_state": [1.], "right_ee_joint_state": [1.]}


class NativeDouble:
    def __init__(self, root):
        self.root = root
        self.reward_manager = self
        self.unstable_envs = set()
        self.take_action_cnt = [0]
        self.step_lim = 80
        self.end_flag, self.success = [False], [True]  # native success starts optimistic
        self.grade_calls = self.captures = 0
        self.robot_manager = self
        self.grip_floor = 0.
        self.cmd = action()
        self.terminate = None
        self.broken = None

    def get_real_endpose(self, robot):
        pose = kin.fk(robot.side, self.cmd[robot.side + "_arm_joint_state"])
        return [[*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]]

    def get_end_effector_real_val(self, robot):
        target = self.cmd[robot.side + "_ee_joint_state"][0]
        return [[max(self.grip_floor, target) * robot.gripper_scale[1]]]

    def get_obs(self):
        assert Path.cwd() == self.root
        self.captures += 1
        if self.broken == "render":
            raise RuntimeError("capture error")
        if self.broken == "unstable":
            self.unstable_envs.add(0)
        state = self.cmd.copy()
        for side in ("left", "right"):
            pose = kin.fk(side, self.cmd[side + "_arm_joint_state"])
            state[side + "_ee_pose"] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        state["ignored"] = "hidden"
        rgb = np.full((48, 64, 3), self.take_action_cnt[0], dtype=np.uint8)
        head = dict(color=rgb, depth=np.ones((48, 64), dtype=np.float32),
                    intrinsic_matrix=[[50, 0, 32], [0, 50, 24], [0, 0, 1]],
                    extrinsic_matrix=np.eye(4), seg="hidden")
        return dict(instruction="move an object", state=state, success=True,
                    additional_info={"test": "hidden"}, env_idx=0,
                    vision={"cam_head": head, "cam_right_wrist": dict(color=rgb),
                            "cam_left_wrist": dict(color=rgb), "../extra": dict(color=rgb)})

    def take_action(self, cmd):
        assert Path.cwd() == self.root
        self.cmd = cmd
        self.take_action_cnt[0] += 1
        if self.broken == "counter":
            self.take_action_cnt[0] += 1
        if self.broken == "act":
            raise RuntimeError("ambiguous action")
        if self.take_action_cnt[0] == self.terminate:
            self.end_flag = [True]

    def get_reward(self, final_check):
        assert final_check and Path.cwd() == self.root
        self.grade_calls += 1
        return [0.]

    def get_score(self, reward_lst):
        assert reward_lst == [0.]
        return [15.]


class TestBridge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.sim = NativeDouble(self.root)
        self.a = rb.make(suite="robodojo", task="test", seed=0, root=self.root)
        # Emulate only an already-reset native client. No Isaac or scene files required.
        self.a._env = self.sim
        self.a._grips = dict(left=1., right=1.)
        self.a._robots = {s: SimpleNamespace(side=s, gripper_scale=[-.01, .05], gripper_bias=.1)
                          for s in self.a._grips}
        self.a._home_steps, self.a._home_reached = 0, None
        self.a.max_steps = self.sim.step_lim

    def test_schema_and_direct_motion(self):
        b = NativeBridge(self.a)
        self.assertEqual(set(b.native_obs), {"vision", "state", "instruction"})
        self.assertEqual(b.schema()["state"]["right_ee_pose"], 7)
        self.assertEqual(len(b.native_obs["state"]), 6)
        self.assertEqual(set(b.native_obs["vision"]), {"cam_head", "cam_left_wrist", "cam_right_wrist"})
        self.assertNotIn("seg", b.native_obs["vision"]["cam_head"])
        np.testing.assert_array_equal(b.native_obs["vision"]["cam_head"]["extrinsic_matrix"], np.eye(4))
        self.assertEqual((self.a.steps, self.sim.grade_calls), (0, 0))
        cmd = action()
        cmd["left_arm_joint_state"][0] = .23
        cmd["right_ee_joint_state"] = [.4]
        fresh = b.step_joint(cmd)
        self.assertEqual(fresh["state"]["left_arm_joint_state"][0], .23)
        self.assertEqual(self.a._grips["right"], .4)
        self.assertEqual(fresh["vision"]["cam_head"]["color"][0, 0, 0], 1)
        self.assertEqual((self.sim.captures, self.a.steps, self.sim.take_action_cnt[0]), (2, 1, 1))

    def test_client_aperture_and_encoder_remain_distinct(self):
        self.sim.grip_floor = .429
        b = NativeBridge(self.a, feedback="client_ee_joint_state")
        cmd = action()
        cmd["right_ee_joint_state"] = [.30]
        view = b.step_joint(cmd)
        self.assertEqual(view["state"]["right_ee_joint_state"], [.30])
        report = b.opening_report()
        self.assertEqual(report["feedback"], "client_ee_joint_state")
        self.assertEqual(report["records"][-1]["right"]["native_target"], .30)
        self.assertAlmostEqual(report["records"][-1]["right"]["measured"], .429)
        self.assertEqual((self.a.steps, self.sim.grade_calls), (1, 0))

    def test_client_mode_rejects_missing_or_out_of_range_opening(self):
        original = self.sim.get_obs
        for val in (None, -.01, 1.01):
            with self.subTest(val=val):
                def invalid_observation(value=val):
                    obs = original()
                    if value is None:
                        obs["state"].pop("left_ee_joint_state")
                    else:
                        obs["state"]["left_ee_joint_state"] = [value]
                    return obs

                self.sim.get_obs = invalid_observation
                with self.assertRaisesRegex(ValueError, "client gripper state"):
                    NativeBridge(self.a, feedback="client_ee_joint_state")
                self.assertEqual(self.a.steps, 0)

    def test_measured_gripper_replaces_target_and_logs_bias(self):
        self.sim.grip_floor = .35
        b = NativeBridge(self.a)
        s = b.start(self.root / "measured")
        requests = iter([dict(op="grip", arm="right", gripper=1), dict(op="stop")])
        views = []
        def choose(view):
            views.append(view)
            return next(requests)
        r = s.run(choose)
        self.assertAlmostEqual(views[-1]["state"]["right"]["gripper"], .35)
        self.assertAlmostEqual(self.sim.cmd["right_ee_joint_state"][0], 0.)
        data = json.loads((self.root / "measured/openings.json").read_text())
        self.assertEqual(len(data["records"]), r["steps"] + 1)
        final = data["records"][-1]["right"]
        self.assertEqual(final["native_target"], 0.)
        self.assertAlmostEqual(final["measured"], .35)
        self.assertAlmostEqual(final["measured_minus_target"], .35)
        self.assertEqual(b.opening_log[0]["step"], 0)

    def test_full_lean_loop(self):
        b = NativeBridge(self.a)
        s = b.start(self.root / "record")
        self.assertIs(type(s.toolkit), NativeToolkit)
        self.assertEqual(s.call(dict(op="back_project", row=24, col=32))["xyz"], (0., 0., -1.))
        todo = iter([dict(op="move_pose", xyz=[.25, -.17, .975], arm="right"),
                     dict(op="grip", arm="right", gripper=1), dict(op="stop")])
        def choose(view):
            self.assertEqual(self.sim.grade_calls, 0)
            self.assertEqual(view["image"][0, 0, 0], self.a.steps)
            return next(todo)
        result = s.run(choose)
        self.assertFalse(result["success"])
        self.assertEqual(self.sim.grade_calls, 1)
        self.assertEqual(self.a.result()["score"], 15.)
        self.assertGreater(result["steps"], 1)
        self.assertEqual(result["steps"], self.a.steps)
        self.assertEqual(self.a.steps, self.sim.take_action_cnt[0])
        self.assertEqual(self.sim.captures, self.a.steps + 1)
        with self.assertRaises(RuntimeError):
            b.verdict()
        with self.assertRaises(RuntimeError):
            b.step_joint(action())

    def test_terminal_feedback(self):
        self.sim.terminate = 2
        b = NativeBridge(self.a)
        s = b.start(self.root / "record")
        r = s.run(lambda _: dict(op="move_pose", xyz=[.25, -.17, .975], arm="right"))
        self.assertEqual(r["steps"], 2)
        self.assertTrue(r["success"])
        self.assertEqual(self.sim.grade_calls, 0)
        self.assertEqual(self.sim.captures, 3)
        self.assertTrue(b.ended())

    def test_budget_and_reset_protection(self):
        self.a.max_steps = self.sim.step_lim = 1
        b = NativeBridge(self.a)
        b.step_joint(action())
        self.assertTrue(b.ended())
        with self.assertRaises(RuntimeError):
            b.step_joint(action())
        with self.assertRaises(RuntimeError):
            NativeBridge(self.a)
        self.a._env = NativeDouble(self.root)
        with self.assertRaises(RuntimeError):
            b.verdict()

    def test_bad_data_fail_closed(self):
        b = NativeBridge(self.a)
        for field, value in [("fake", 1), ("left_arm_joint_state", [1.] * 7),
                             ("right_ee_joint_state", [1.1]), ("right_ee_joint_state", [np.nan])]:
            with self.assertRaises(ValueError):
                b.step_joint({**action(), field: value})
        self.assertEqual(self.sim.take_action_cnt[0], 0)
        for key in ("depth", "intrinsic_matrix", "extrinsic_matrix"):
            with rb._working_dir(self.root):
                raw = self.sim.get_obs()
            del raw["vision"]["cam_head"][key]
            with self.assertRaises(ValueError):
                public_obs(raw)
        del raw["state"]["left_ee_pose"]
        with self.assertRaisesRegex(ValueError, "left_ee_pose"):
            public_obs(raw)

    def test_no_retry_after_action_or_observation_failure(self):
        cwd = os.getcwd()
        for error in ("render", "act", "counter", "unstable"):
            with self.subTest(error=error):
                self.a._env = NativeDouble(self.root)
                self.a.steps = 0
                b = NativeBridge(self.a)
                self.a._env.broken = error
                with self.assertRaises(RuntimeError):
                    b.step_joint(action())
                count = self.a._env.take_action_cnt[0]
                self.assertTrue(b.ended())
                with self.assertRaises(RuntimeError):
                    b.step_joint(action())
                with self.assertRaises(RuntimeError):
                    b.verdict()
                self.assertEqual(self.a._env.take_action_cnt[0], count)
                self.assertEqual(self.a._env.grade_calls, 0)
                self.assertEqual(os.getcwd(), cwd)
