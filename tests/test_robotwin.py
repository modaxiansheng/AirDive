"""CPU-only interface tests. No SAPIEN imports, model calls, or GPU use."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from airdive.adapters import robotwin as rt
from airdive.api import Target
from scripts.robotwin_jobs import jobs


def _head():
    # Camera points straight down, 0.7 m above the observed plane.
    return dict(rgb=np.arange(30 * 40 * 3).astype("uint8").reshape(30, 40, 3),
                depth=np.full((30, 40), 700.),
                intrinsic_cv=np.array([[30., 0., 20.], [0., 30., 15.], [0., 0., 1.]]),
                extrinsic_cv=np.array([[1., 0., 0., -.2], [0., -1., 0., 0.],
                                       [0., 0., -1., 1.424]]))


class GeometryTest(unittest.TestCase):
    def test_depth_and_support(self):
        head = _head()
        head["depth"][:5] = 630
        head["depth"][0, 0] = 0
        cam = rt._camera(head)
        np.testing.assert_allclose(cam.T[:, 3], [.2, 0., 1.424, 1.])
        self.assertTrue(np.isnan(cam.depth[0, 0]))
        self.assertAlmostEqual(cam.depth[6, 5], .7)
        self.assertAlmostEqual(rt._support(cam), .724)
        cam.depth.fill(np.nan)
        with self.assertRaises(ValueError):
            rt._support(cam)
        head["rgb"].fill(0)
        with self.assertRaises(ValueError):
            rt._camera(head)

    def test_dual_command(self):
        poses = {a: [x, 0., .9, 1., 0., 0., 0.] for a, x in (("left", -.2), ("right", .2))}
        for arm, i in [("left", 0), ("right", 1)]:
            for yaw in (0., .8, -.9):
                tcp = rt._pinch(poses[arm]) + [.01, .02, -.04]
                cmd = rt._action(Target(arm, tcp, 0., yaw), poses,
                                 {"left": 1., "right": 1.}).reshape(2, 8)
                np.testing.assert_allclose(rt._pinch(cmd[i]), tcp)
                np.testing.assert_allclose(cmd[1-i], poses[rt._ARMS[1-i]] + [1.])
                rot = Rotation.from_quat(np.roll(cmd[i, 3:7], -1)).as_matrix()
                np.testing.assert_allclose(rot[:, 0], [0., 0., -1.], atol=1.e-8)
                jaw = np.array([-np.sin(yaw), np.cos(yaw), 0.])
                self.assertAlmostEqual(abs(rot[:, 1] @ jaw), 1.)
                self.assertEqual(cmd[i, 7], 0.)
        far = Target("left", np.array([.3, .4, .5]), 1.)
        cmd = rt._action(far, poses, dict(left=0., right=0.))
        self.assertAlmostEqual(np.linalg.norm(rt._pinch(cmd) - rt._pinch(poses["left"])), .15)


class SimulatorTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        suite = self.root / "env_cfg/eval/all_tasks.yml"
        suite.parent.mkdir(parents=True)
        suite.write_text("tasks: [test_task]\n")
        lang = self.root / "description/task_instruction/test_task.json"
        lang.parent.mkdir(parents=True)
        lang.write_text('{"full_description":"press the button"}')
        self.screened = False
        self.seeds = []
        self.robot = SimpleNamespace(
            left_entity=SimpleNamespace(get_qpos=lambda: np.array([.045, .045, .025, .020])),
            left_active_joints=["l1", "l2", "r1", "r2"],
            left_gripper=[("l1",), ("l2",)], right_gripper=[("r1",), ("r2",)],
            left_gripper_scale=[-.01, .045], right_gripper_scale=[-.01, .045],
            get_left_gripper_val=lambda: 1., get_right_gripper_val=lambda: 0.)
        self.api = SimpleNamespace(
            __file__=str(self.root / "scripts/eval_policy_xpolicylab.py"),
            class_decorator=lambda _: self,
            load_task_args=lambda _: (dict(camera={}, data_type={}, eval_instruction="unseen"),
                                      "aloha-agilex"),
            build_instruction=lambda *args: "official instruction")
        for mock in (patch.dict(sys.modules, eval_policy_xpolicylab=self.api),
                     patch.object(sys, "path", list(sys.path))):
            mock.start()
            self.addCleanup(mock.stop)

    def setup_demo(self, **args):
        self.seeds.append(args["seed"])
        self.assertTrue(args["data_type"]["depth"])
        self.assertFalse(args["data_type"]["actor_segmentation"])
        self.step_lim, self.take_action_cnt, self.eval_success = 1, 0, False
        self.plan_success = True

    def play_once(self):
        self.screened = True
        self.eval_success = True
        return {"private": "discard"}

    def check_success(self):
        return self.eval_success

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_instruction(self):
        return self.instruction

    def get_obs(self):
        return {"observation": {"head_camera": _head()}}

    def get_arm_pose(self, key):
        return [.2 if key == "right" else -.2, 0., 1., 1., 0., 0., 0.]

    def take_action(self, action, action_type):
        self.assertEqual(action_type, "ee")
        self.assertEqual(action.shape, (16,))
        self.take_action_cnt += 1
        self.eval_success = self.succeed

    def close_env(self):
        pass

    def test_seed_isolation_and_native_success(self):
        previous = Path.cwd()
        for expert in (False, True):
            self.seeds.clear()
            self.succeed = expert
            env = rt.make(root=self.root, suite="robotwin", task=0, seed=100000,
                          config="demo_randomized", expert_check=expert)
            obs = env.reset()
            self.assertEqual(Path.cwd(), previous)
            self.assertEqual(self.screened, expert)
            self.assertEqual(self.seeds, [100000] * (2 if expert else 1))
            self.assertEqual(obs.instruction, "official instruction" if expert else "press the button")
            self.assertEqual(obs.arms["right"].opening, .5)
            self.assertFalse(env.result()["success"])
            self.assertTrue(env.step(Target("left", np.array([0., 0., 1.]), 0.)))
            self.assertEqual(env.result()["success"], self.succeed)
            self.assertEqual(env.steps, env.max_steps)
            with self.assertRaises(RuntimeError):
                env.step(Target("right", np.array([0., 0., 1.]), 1.))
            env.close()

    def test_rejected_seed_is_not_replaced(self):
        previous = Path.cwd()
        env = rt.make(root=self.root, suite="robotwin", task="test_task", seed=287)
        with patch.object(self, "check_success", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "rejected seed 287"):
                env.reset()
        self.assertEqual(Path.cwd(), previous)
        self.assertEqual(self.seeds, [287])

    def test_manifest_keeps_configs_paired(self):
        records = list(jobs(self.root, seed=500, count=2, all_tasks=True))
        self.assertEqual([r["seed"] for r in records], [500, 501, 500, 501])
        self.assertEqual([r["config"] for r in records],
                         ["demo_clean"] * 2 + ["demo_randomized"] * 2)
        self.assertFalse(any(r["expert_check"] for r in records))
        with self.assertRaises(ValueError):
            list(jobs(self.root, tasks=["not_present"]))
