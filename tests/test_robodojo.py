"""CPU-only adapter contract tests. They do not produce benchmark results."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from airdive.adapters import robodojo
from airdive.api import Target
from scripts.robodojo_jobs import jobs


def head():
    return {
        "color": np.arange(40 * 40 * 3, dtype=np.uint8).reshape(40, 40, 3),
        "depth": np.full((40, 40), .5, dtype=np.float32),
        "intrinsic_matrix": np.array([[32., 0., 20.], [0., 32., 20.], [0., 0., 1.]]),
        "extrinsic_matrix": np.array([[1., 0., 0., 0.], [0., 1., 0., 0.],
                                       [0., 0., 1., 1.265], [0., 0., 0., 1.]]),
    }


class RoboDojoTests(unittest.TestCase):
    def test_offline_inventory_preserves_variant_layout_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "task/RoboDojo/config/_task.yml"
            config.parent.mkdir(parents=True)
            config.write_text("common: {eval_nums: 50}\ntasks:\n"
                              "  stack_blocks: {eval_nums: 25}\n"
                              "  stack_blocks_random: {eval_nums: 25}\n")
            inventory = {"tasks": [{"name": name, "runnable": True}
                                   for name in ("align_blocks", "stack_blocks", "stack_blocks_random")]}
            with patch("scripts.robodojo_jobs.subprocess.check_output", return_value=json.dumps(inventory)):
                full = list(jobs(root, seed=2, full=True))
                self.assertEqual(len(full), 100)
                self.assertEqual(len({(j["task"], j["episode"]) for j in full}), 100)
                self.assertEqual(full[-1], dict(suite="robodojo", task="stack_blocks_random",
                                               seed=2, episode=24))
                self.assertEqual(len(list(jobs(root, seed=1, tasks=["align_blocks"]))), 1)
                with self.assertRaises(ValueError):
                    list(jobs(root, seed=0, tasks=["typo"]))

    def test_camera_depth_and_axes(self):
        view = head()
        view["depth"][0, :3] = [0., np.inf, -1.]
        camera = robodojo._camera(view)
        self.assertTrue(np.isnan(camera.depth[0, :3]).all())
        np.testing.assert_allclose(camera.T @ [0., .01, .5, 1.], [0., -.01, .765, 1.])
        self.assertAlmostEqual(robodojo._support(camera, .765), .765)
        view["depth"].fill(0.)
        with self.assertRaises(ValueError):
            robodojo._camera(view)

    def test_tcp_offset_and_step_bound(self):
        qw = np.sqrt(.5)
        # +90 degrees around Y maps +X to -Z, +Y stays the opening direction.
        pose = [.1, .2, .945, qw, 0., qw, 0.]
        target = Target("left", np.array([.4, .2, .8]), 1.)
        goal = robodojo._link_goal(pose, .145, target)
        pos, rot = robodojo._link(goal)
        np.testing.assert_allclose(pos + rot.apply([.145, 0., 0.]), [.124, .2, .8])
        np.testing.assert_allclose(rot.apply([0., 1., 0.]), [0., 1., 0.], atol=1e-9)

    def test_missing_layout_is_an_error_before_isaac_import(self):
        with TemporaryDirectory() as directory, patch.object(robodojo, "_app") as app:
            task = robodojo.make(suite="robodojo", task="stack_blocks", seed=1, root=directory)
            with self.assertRaises(FileNotFoundError):
                task.reset()
            app.assert_not_called()

    def test_cpu_articulations_keep_their_physics_objects(self):
        for source in ({}, {"device": "cpu", "use_fabric": True}):
            robodojo._configure_fabric(source, {"Articulation": [{}]}, "6.1.0")
            self.assertFalse(source["use_fabric"])

    def test_fabric_retains_native_cloth_and_legacy_settings(self):
        sim = {}
        robodojo._configure_fabric(sim, {"Garment": [{}]}, "6.1.0")
        robodojo._configure_fabric(sim, {"Geometry": [{}]}, "5.1.0")
        self.assertEqual(sim, {})
        robodojo._configure_fabric(sim, {"Geometry": [{}]}, "6.1.0")
        self.assertTrue(sim["use_fabric"])
        gpu = {"device": "cuda:0"}
        robodojo._configure_fabric(gpu, {"Articulation": [{}]}, "6.1.0")
        self.assertTrue(gpu["use_fabric"])

    def _episode(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        files = ["src/eval_client/eval_env.py", "task/RoboDojo/tasks/stack_blocks.py",
                 "Assets/Robots/x5/curobo.yml", "Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_0.json"]
        for path in files:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).touch()
        env = SimpleNamespace(
            reset=Mock(), close=Mock(), run_reward=Mock(), get_score=Mock(),
            step_lim=2, take_action_cnt=[0], success=[True], end_flag=[False], unstable_envs=set(),
            seed_manager=SimpleNamespace(seed_info={0: {"scene_layout": files[-1]}}),
            reward_manager=SimpleNamespace(get_reward=Mock(return_value=[0.]),
                                           get_score=Mock(return_value=[25.])),
            get_obs=Mock(return_value={
                "instruction": "stack the blocks", "vision": {"cam_head": head()},
                "extra_info": {"detailed_instruction": "ignored"}, "hidden_objects": ["ignored"],
            }),
        )
        manager = env.robot_manager = SimpleNamespace(
            robot_list=[SimpleNamespace(type="target", robot_name="x5", arm_name=s + "_arm",
                                       default_root_pos=[0., 0., .765], gripper_bias=.145,
                                       gripper_scale=[-.01, .044]) for s in ("left", "right")],
            get_real_endpose=Mock(return_value={0: [.1, .2, .945, 1., 0., 0., 0.]}),
            get_joint=Mock(return_value={0: np.zeros(6)}),
            get_end_effector_real_val=Mock(return_value={0: [.022, .022]}),
            solve_ik=Mock(return_value={"status": "Success", "joint_value": np.ones(6)}),
        )

        def advance(action):
            env.take_action_cnt[0] += 1
            if env.take_action_cnt[0] == env.step_lim:
                env.end_flag[0] = True
                env.success[0] = False

        env.take_action = Mock(side_effect=advance)
        wrapper = robodojo.make(suite="robodojo", task="stack_blocks", seed=0, root=root)
        self.addCleanup(wrapper.close)
        cwd = Path.cwd()
        with patch.object(robodojo, "_create", return_value=env):
            obs = wrapper.reset()
        self.assertEqual(Path.cwd(), cwd)
        env.reset.assert_called_once_with(seed=[0])
        env.run_reward.assert_called_once()
        self.assertEqual(obs.instruction, "stack the blocks")
        self.assertEqual(obs.arms["left"].opening, .5)
        np.testing.assert_allclose(obs.arms["left"].xyz, [.245, .2, .945])
        self.assertEqual(manager.solve_ik.call_count, 0)
        return wrapper, env

    def test_early_exit_does_not_accept_initial_success_sentinel(self):
        adapter, env = self._episode()
        self.assertFalse(adapter.result()["success"])
        self.assertEqual(adapter.result()["score"], 25.)
        env.reward_manager.get_reward.assert_called_once_with(final_check=True)
        env.reward_manager.get_score.assert_called_once_with(reward_lst=[0.])

    def test_native_step_timeout_and_failed_ik(self):
        adapter, env = self._episode()
        target = Target("left", np.array([.35, .2, .84]), 0.)
        self.assertFalse(adapter.step(target))
        action = env.take_action.call_args.args[0]
        np.testing.assert_allclose(action["left_arm_joint_state"], .16)
        np.testing.assert_allclose(action["right_arm_joint_state"], 0.)
        self.assertEqual(action["left_ee_joint_state"], [0.])
        self.assertEqual(action["right_ee_joint_state"], [1.])
        env.robot_manager.solve_ik.return_value = {"status": "Fail"}
        self.assertTrue(adapter.step(target))
        self.assertEqual(adapter.steps, adapter.max_steps)
        self.assertFalse(adapter.result()["success"])
        self.assertEqual(adapter.result()["ik_misses"], 1)
        env.reward_manager.get_reward.assert_not_called()
        with self.assertRaises(RuntimeError):
            adapter.step(target)

    def test_native_success_and_unstable_are_distinct(self):
        adapter, env = self._episode()
        env.end_flag[0] = True
        env.unstable_envs.add(0)
        with self.assertRaises(RuntimeError):
            adapter.result()
        env.unstable_envs.clear()
        self.assertEqual(adapter.result()["score"], 100.)
        self.assertTrue(adapter.result()["success"])

    def test_home_uses_reset_encoders_and_remaining_budget(self):
        adapter, env = self._episode()
        adapter.step(Target("left", np.ones(3), 0.))
        env.robot_manager.get_joint.return_value[0][:] = 1.
        self.assertTrue(adapter.home())
        self.assertEqual(adapter.steps, 2)
        self.assertEqual(adapter.result()["home_steps"], 1)
        self.assertFalse(adapter.result()["home_reached"])
        action = env.take_action.call_args.args[0]
        np.testing.assert_allclose(action["left_arm_joint_state"], .84)
        self.assertEqual(action["left_ee_joint_state"], [1.])
        self.assertFalse(adapter.result()["success"])

    def test_home_does_not_claim_task_success(self):
        adapter, env = self._episode()
        env.robot_manager.get_end_effector_real_val.return_value[0] = [.044, .044]
        self.assertFalse(adapter.home())
        self.assertTrue(adapter.result()["home_reached"])
        self.assertEqual(adapter.result()["home_steps"], 0)
        self.assertFalse(adapter.result()["success"])
        env.take_action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
