"""CPU checks with synthetic RGB-D observations, independent of any simulator."""
from unittest import TestCase

import cv2
import numpy as np

from airdive.api import Camera, Observation
from airdive.geometry import contact, destination
from scripts.dojo_blocks import stack_plan


UNORDERED = "Stack the three blocks with different textures."
ORDERED = ("Stack the blocks from bottom to top in the order of red, orange, and green, "
           "then reset the robot arm.")
RED, ORANGE, GREEN = (210, 12, 12), (230, 120, 9), (12, 165, 52)


def scene(text=UNORDERED):
    rgb = np.full((160, 240, 3), 145, np.uint8)
    depth = np.ones((160, 240), np.float32)
    intrinsics = np.array([[450., 0, 120], [0, 450., 80], [0, 0, 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    return Observation(text, Camera(rgb, depth, intrinsics, pose), {}, .7)


def block(obs, x, colour, height=.04, y=80):
    region = np.s_[y-10:y+11, x-10:x+11]
    obs.camera.depth[region] = 1. - height
    obs.camera.rgb[region] = colour


def centre(box):
    return (box[0] + box[2]) * .12, (box[1] + box[3]) * .08


class StackTests(TestCase):
    def test_unordered_uses_the_middle_support_and_ignores_distractors(self):
        obs = scene()
        for x in (40, 105, 195):
            block(obs, x, (80, 80, 80))
        obs.camera.depth[10:20, 15:120] = .96  # narrow background edge
        obs.camera.depth[102:, :20] = .955    # clipped foreground
        block(obs, 159, RED, y=130)
        obs.camera.depth[105:120, 149:170] = .78  # arm extending outside the height band
        obs.camera.depth[120:141, 148] = .78
        plan = stack_plan(obs, [])
        self.assertEqual(plan.action, "pick")
        self.assertAlmostEqual(centre(plan.destination)[0], 105, delta=1)
        self.assertAlmostEqual(centre(plan.source)[0], 40, delta=1)

    def test_adjacent_finger_requires_majority_table_support(self):
        obs = scene()
        for x in (40, 105, 195):
            block(obs, x, (240, 240, 240))
        obs.camera.depth[69, 94:117] = .78
        self.assertIsNotNone(stack_plan(obs, []))
        obs.camera.depth[70:91, 94] = np.nan
        obs.camera.depth[91, 94:103] = np.nan
        self.assertIsNone(stack_plan(obs, []))

    def test_colour_order_survives_sensor_noise_and_does_not_follow_history_alone(self):
        obs = scene(ORDERED)
        for x, colour in ((40, GREEN), (114, RED), (192, ORANGE)):
            block(obs, x, colour)
        rng = np.random.default_rng(6)
        noise = rng.normal(0, 28, obs.camera.rgb.shape)
        obs.camera.rgb[:] = np.clip(obs.camera.rgb + noise, 0, 255).astype(np.uint8)
        plan = stack_plan(obs, [])
        self.assertAlmostEqual(centre(plan.source)[0], 192, delta=1)
        self.assertAlmostEqual(centre(plan.destination)[0], 114, delta=1)
        self.assertEqual(plan, stack_plan(obs, ["released"]))
        obs.instruction = ORDERED.replace("bottom to top", "top to bottom")
        self.assertAlmostEqual(centre(stack_plan(obs, []).destination)[0], 40, delta=1)

    def test_second_placement_requires_a_visible_double_height_face(self):
        for text in (UNORDERED, ORDERED):
            obs = scene(text)
            block(obs, 65, GREEN)
            block(obs, 170, ORANGE)
            self.assertIsNone(stack_plan(obs, ["released"]))
            block(obs, 170, ORANGE, .08)
            self.assertIsNone(stack_plan(obs, []))
            plan = stack_plan(obs, ["released"])
            self.assertAlmostEqual(centre(plan.source)[0], 65, delta=1)
            self.assertAlmostEqual(centre(plan.destination)[0], 170, delta=1)
        block(obs, 170, GREEN, .08)
        block(obs, 65, ORANGE)
        self.assertIsNone(stack_plan(obs, ["released"]))

    def test_full_foreground_box_is_centred_on_the_top(self):
        obs = scene()
        for x in (40, 105, 195):
            block(obs, x, RED)
        obs.camera.depth[91:98, 95:116] = .98
        plan = stack_plan(obs, [])
        self.assertGreaterEqual(plan.destination[3] * .16, 98)
        self.assertAlmostEqual(centre(plan.destination)[1], 80, delta=1)
        self.assertAlmostEqual(destination(obs, plan.destination)[1], 0., delta=.003)
        self.assertAlmostEqual(contact(obs, plan.source).top, .74, delta=.001)

    def test_overlapping_projections_and_missing_depth_defer(self):
        obs = scene()
        for x, y in ((50, 65), (68, 83), (165, 80)):
            polygon = np.array([[x-14, y], [x, y-14], [x+14, y], [x, y+14]])
            cv2.fillConvexPoly(obs.camera.depth, polygon, .96)
        self.assertIsNone(stack_plan(obs, []))
        obs.camera.depth[:] = np.nan
        self.assertIsNone(stack_plan(obs, []))

    def test_ambiguous_colours_wrong_counts_and_other_instructions_defer(self):
        obs = scene(ORDERED)
        for x in (40, 105, 195):
            block(obs, x, RED)
        self.assertIsNone(stack_plan(obs, []))
        obs.instruction = "Pick up the block."
        self.assertIsNone(stack_plan(obs, []))
        obs.instruction = UNORDERED
        block(obs, 150, GREEN)
        self.assertIsNone(stack_plan(obs, []))
