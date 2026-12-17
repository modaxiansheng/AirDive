"""Metric straightedge sweeps with RGB-D fixtures and a CPU-only actuator."""
from time import perf_counter
from unittest import TestCase

import cv2
import numpy as np

from airdive.api import Arm, Camera, Observation
from airdive.control import Servo
from airdive.planner import PlanningError
from scripts.dojo_align import align_plan, approach, finish


INSTRUCTION = ("Use the set square to push the three blocks into a straight, "
               "aligned row, then reset the robot arm.")


def scene(angle=.0, side=1, tool=True, offsets=(.07, .13, .09), shift=.0):
    rgb = np.full((320, 460, 3), 180, np.uint8)
    depth = np.ones((320, 460), np.float32)
    K = np.array([[600., 0, 230], [0, 600., 160], [0, 0, 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    arms = {k: Arm(np.array([x, -.20, .85]), 1.) for k, x in
            (("a", -.25), ("b", .25))}
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]]) * side
    origin = -.08 * v + np.array([shift, .0])

    def face(centre, width, height, z):
        poly = [centre + dx * width * u / 2 + dy * height * v / 2
                for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pixels = np.rint(np.asarray(poly) * [600, -600] / (1-z) + [230, 160])
        cv2.fillConvexPoly(depth, pixels.astype(np.int32), 1-z)

    if tool:
        face(origin, .49, .022, .011)
    for x, d in zip((-.12, .0, .125), offsets):
        face(origin + x*u + d*v, .035, .035, .035)
    return Observation(INSTRUCTION, Camera(rgb, depth, K, pose), arms, .7)


class Sim:
    def __init__(self, obs):
        self.arms = obs.arms
        self.steps = 0
        self.max_steps = 200

    def proprio(self):
        return self.arms

    def step(self, target):
        self.arms[target.arm] = Arm(target.xyz.copy(), target.opening)
        self.steps += 1
        return False


class AlignTests(TestCase):
    def test_sloped_blade_uses_footprint_with_a_continuous_crest(self):
        obs = scene()
        depth = obs.camera.depth
        y, x = np.nonzero(np.isclose(depth, .989))
        profile = (y - min(y)) / (max(y) - min(y))
        depth[y, x] = 1. - (.003 + .017 * (1 - np.abs(2 * profile - 1)))
        plan = align_plan(obs, [])
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan.direction[1], 1., delta=.02)
        depth[y[x < 220], x[x < 220]] = .996
        self.assertIsNone(align_plan(obs, []))

    def test_sweep_normal_and_contact_height_follow_depth(self):
        for angle, side in ((.0, 1), (.31, -1), (-.33, 1)):
            obs = scene(angle, side, shift=.025)
            plan = align_plan(obs, [])
            self.assertEqual(plan.action, "push")
            self.assertEqual(plan.arms, ("a", "b"))
            normal = np.array([-np.sin(angle), np.cos(angle)]) * side
            np.testing.assert_allclose(plan.direction, normal, atol=.012)
            self.assertGreater(plan.depth, obs.table_z)
            self.assertLess(plan.depth, obs.table_z + .011)
            start = np.array(plan.start)
            progress = (start - [.025, 0.]) @ normal + .08
            self.assertTrue(np.all(progress < -.03))
            self.assertTrue(np.all(progress + plan.travel > .12))

    def test_farther_block_changes_travel(self):
        near = align_plan(scene(), [])
        far = align_plan(scene(offsets=(.07, .17, .09)), [])
        self.assertAlmostEqual(far.travel - near.travel, .04, delta=.003)

    def test_missing_mixed_and_ambiguous_scenes_defer(self):
        for obs in (scene(tool=False), scene(offsets=(.07, .13)),
                    scene(offsets=(.07, -.08, .09))):
            self.assertIsNone(align_plan(obs, []))
        obs = scene()
        obs.camera.depth[:] = np.nan
        self.assertIsNone(align_plan(obs, []))
        obs = scene()
        obs.instruction = "Stack the three blocks, then reset the robot arm."
        self.assertIsNone(align_plan(obs, []))
        obs = scene()
        del obs.arms["a"]
        self.assertIsNone(align_plan(obs, []))

    def test_complete_sweep_then_home_and_retry_after_failure(self):
        obs = scene()
        with self.assertRaises(PlanningError):
            align_plan(obs, ['["push", [], []]'])
        plan = align_plan(obs, ['["push", [], []] failed: motion stalled'])
        sim = Sim(obs)
        moves = []
        servo = Servo(sim, perf_counter(), moves)
        finish(servo, obs, plan, approach(servo, obs, plan))
        pushes = [m for m in moves if m["phase"] == "push"]
        self.assertGreater(len(pushes), 2)
        self.assertLess(sim.steps, sim.max_steps - 32)
        self.assertEqual([m["arm"] for m in pushes], ["a", "b"] * (len(pushes) // 2))
        for j, arm in enumerate(plan.arms):
            path = np.array([m["xyz"][:2] for m in pushes[j::2]])
            self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), .0091)
            np.testing.assert_allclose(path[-1] - plan.start[j],
                                       plan.travel * np.asarray(plan.direction))
            self.assertAlmostEqual(sim.proprio()[arm].xyz[2], plan.clearance)
