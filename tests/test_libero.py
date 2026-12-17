"""CPU contract tests, with no environment packages or task assets required."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from airdive.adapters import libero
from airdive.api import Target
from scripts.libero_jobs import check_pro_reference, jobs


DOWN = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])


class Panda:
    """Stub of just the public reset, camera calibration and OSC boundary."""

    def __init__(self, **options):
        self.options = options
        self.actions = []
        self.language_instruction = "new instruction"
        self.robots = [NS(eef_site_id=0)]
        self.sim = NS(
            model=NS(stat=NS(extent=1.), vis=NS(map=NS(znear=.1, zfar=10.)),
                     camera_name2id=lambda name: 0, cam_fovy=[90.]),
            data=NS(cam_xmat=np.eye(3)[None], cam_xpos=[[0., 0., 1.]],
                    site_xmat=DOWN[None]),
            render=self.render,
        )
        self.images = np.zeros((12, 12, 3), dtype=np.uint8)
        self.depth = np.full((12, 12), 0.9 / 0.99)
        self.done = False
        self.closed = False

    def render(self, **params):
        if self.options["use_camera_obs"]:
            raise AssertionError("Re-render would bypass Plus sensor corruption")
        return self.images, self.depth

    def seed(self, seed):
        self._seed = seed

    def reset(self):
        self.actions.clear()

    def set_init_state(self, state):
        self.state = state

    def step(self, action):
        self.actions.append(action)
        # Include distractor fields so tests can detect leakage.
        raw = {"robot0_eef_pos": np.zeros(3),
               "robot0_gripper_qpos": np.array([.02, -.02]),
               "agentview_image": self.images + 42,
               "agentview_depth": self.depth[..., None],
               "objects": {"privileged": "hidden"}}
        return raw, 1., self.done, {"score": 1.}

    def close(self):
        self.closed = True


def mock_task(*args):
    return Panda, "unused.bddl", np.array([[0.], [1.]]), "original instruction"


class LiberoTests(unittest.TestCase):
    def test_manifest_sizes_and_unique_initial_states(self):
        for variant, n_smoke, n_full in (("base", 4, 2000), ("plus", 28, 10030),
                                         ("pro", 16, 8000)):
            smoke = list(jobs(variant))
            full = list(jobs(variant, full=True))
            self.assertEqual(len(smoke), n_smoke)
            self.assertEqual(len(full), n_full)
            keys = {(r["suite"], r["task"], r["episode"]) for r in full}
            self.assertEqual(len(keys), n_full)
            for r in smoke:
                self.assertIn((r["suite"], r["task"], r["episode"]), keys)
                self.assertEqual(r["episode"], r["seed"])
            for row in full:
                libero.make(**row)

    def test_reference_is_read_only_and_checks_native_limits(self):
        first = next(jobs("pro"))
        data = ("suite,task,init_state,env_seed,max_steps\n"
                "libero_goal_object,9,49,49,300\n")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "jobs.csv"
            path.write_text(data)
            check_pro_reference([first], path)
            with self.assertRaises(ValueError):
                check_pro_reference([dict(first, seed=0)], path)
            self.assertEqual(path.read_text(), data)
            path.write_text(data.replace("300", "280"))
            with self.assertRaises(ValueError):
                check_pro_reference([first], path)

    def test_variant_and_budget(self):
        for suite, cap in libero.HORIZONS.items():
            for suffix in ("swap", "object", "lan", "task"):
                e = libero.make(suite=suite + "_" + suffix, task=2, seed=3, variant="pro")
                self.assertEqual(cap, e.max_steps)
        self.assertEqual(sum(libero.PLUS_COUNTS.values()), 10030)
        with self.assertRaises(ValueError):
            libero.make(suite="libero_spatial", task=0, seed=1, variant="plus", episode=1)
        with self.assertRaises(ValueError):
            libero.make(suite="libero_goal", task=0, seed=1, variant="pro")
        with self.assertRaises(ValueError):
            libero.make(suite="libero_goal_lan", task=0, seed=1)

    def test_camera_orientation_and_backprojection(self):
        panda = Panda()
        panda.images[0, 0, 0] = 91
        panda.depth[0, 0] = 1.0
        cam = libero._camera(panda.sim, panda.images, panda.depth, True)
        self.assertEqual(cam.rgb[-1, 0, 0], 91)
        self.assertTrue(np.isnan(cam.depth[-1, 0]))
        self.assertAlmostEqual(cam.K[0, 0], 6.)
        self.assertAlmostEqual(cam.K[1, 2], 5.5)
        self.assertAlmostEqual(cam.depth[0, 0], 1.)
        np.testing.assert_allclose(cam.T[:3, :3], np.diag([1, -1, -1]))
        self.assertAlmostEqual(libero._support(cam), 0., places=5)
        cam.depth.fill(np.nan)
        with self.assertRaises(ValueError):
            libero._support(cam)

    def test_osc_clipping_gripper_sign_and_symmetry(self):
        t = Target("right", np.array([.025, -.4, .3]), 1., np.pi)
        action = libero._action(t, np.zeros(3), DOWN)
        np.testing.assert_allclose(action, [.5, -1, 1, 0, 0, 0, -1], atol=1e-8)
        t.opening, t.yaw = 0., .1
        np.testing.assert_allclose(libero._action(t, np.zeros(3), DOWN)[3:], [0, 0, .2, 1])
        t.xyz[0] = np.inf
        with self.assertRaises(ValueError):
            libero._action(t, np.zeros(3), DOWN)

    @patch.object(libero, "_task", mock_task)
    def test_pro_native_done_initial_state_and_no_object_fields(self):
        e = libero.make(suite="libero_goal_lan", task="4", seed=13, episode=1, variant="pro")
        obs = e.reset()
        sim = e._env
        self.assertEqual(sim._seed, 13)
        np.testing.assert_array_equal(sim.state, [1.])
        self.assertEqual(len(sim.actions), 10)
        self.assertEqual(e.steps, 0)
        self.assertEqual(obs.instruction, "new instruction")
        self.assertEqual(obs.arms["right"].opening, .5)
        self.assertNotIn("objects", e._raw)
        sim.done = True
        self.assertTrue(e.step(Target("right", np.zeros(3), 1.)))
        self.assertTrue(e.result()["success"])
        self.assertEqual(e.steps, 1)
        e.close()
        self.assertTrue(sim.closed)

    @patch.object(libero, "_task", mock_task)
    def test_timeout_and_new_composite_controller_frame(self):
        e = libero.make(suite="libero_spatial", task=0, seed=0)
        e.reset()
        turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        osc = NS(origin_ori=turn, input_ref_frame="base")
        e._env.robots = [NS(eef_site_id={"right": 0}, part_controllers={"right": osc})]
        t = Target("right", np.array([.01, 0., 0.]), 1.)
        self.assertFalse(e.step(t))
        np.testing.assert_allclose(e._env.actions[-1][:3], [0., -.2, 0.])
        e.steps = e.max_steps - 1
        self.assertTrue(e.step(t))
        self.assertFalse(e.result()["success"])
        with self.assertRaises(RuntimeError):
            e.step(t)
        e.close()

    @patch.object(libero, "_task", mock_task)
    def test_plus_keeps_wrapped_rgb_and_instruction(self):
        e = libero.make(suite="libero_10", task=0, seed=0, variant="plus")
        with patch.dict(sys.modules, {"robosuite": NS(macros=NS(IMAGE_CONVENTION="opengl"))}):
            obs = e.reset()
        self.assertEqual(obs.instruction, "original instruction")
        self.assertTrue((obs.camera.rgb == 42).all())
        self.assertNotIn("objects", e._raw)
        e.close()


if __name__ == "__main__":
    unittest.main()
