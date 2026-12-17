"""CPU-only RGB-D and gripper checks for edge-on coin insertion."""
from time import perf_counter
from unittest import TestCase

import numpy as np

from airdive.api import Arm, Camera, Observation
from airdive.control import Servo
from airdive.planner import PlanningError
from scripts.dojo_slot import approach, finish, slot_plan


def scene(coin_angle=.2, slot_angle=-.12, side=1, coin=True, hole=True,
          extra=False, contrast=True, recess=.055, slot_span=.039):
    """Ray-cast a vertical disk and a raised bank, with an oblique optical axis."""
    rows, cols = 300, 440
    y, x = np.indices((rows, cols))
    K = np.array([[390., 0, cols/2], [0, 390., rows/2], [0, 0, 1.]])
    c, s = np.cos(.63), np.sin(.63)
    pose = np.array([[1., 0, 0, 0], [0, -c, s, -.45], [0, -s, -c, 1.32], [0, 0, 0, 1.]])
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ (pose[:3, :3] @ np.linalg.inv(K)).T
    origin = pose[:3, 3]
    rgb = np.full((rows, cols, 3), 130, np.uint8)

    def plane(z):
        return (z - origin[2]) / rays[..., 2]

    table, rim = .7, .795
    depth = plane(table)
    top = plane(rim)
    xy = origin[:2] + rays[:, :, :2] * top[:, :, None] - [side*.185, .032]
    u = np.array([np.cos(slot_angle), np.sin(slot_angle)])
    v = np.array([-u[1], u[0]])
    bank = np.linalg.norm(xy, axis=-1) < .078
    depth[bank] = top[bank]
    rgb[bank] = [218, 113, 120]
    if hole:
        gap = (abs(xy @ u) < slot_span / 2) & (abs(xy @ v) < .0035)
        depth[gap] = plane(rim-recess)[gap]
        if contrast:
            rgb[gap] = 8

    def disk(centre):
        axis = np.array([np.cos(coin_angle), np.sin(coin_angle)])
        normal = np.array([-axis[1], axis[0]])
        offset = origin[:2] - centre
        direction = rays[:, :, :2]
        for face in (-.001, .001):
            distance = (face - offset @ normal) / (direction @ normal)
            horizontal = offset @ axis + distance * (direction @ axis)
            vertical = origin[2] + distance * rays[..., 2] - table - .016
            hit = ((horizontal**2 + vertical**2 < .016**2)
                   & (distance > 0) & (distance < depth))
            depth[hit] = distance[hit]
            rgb[hit] = [211, 163, 58]

    if coin:
        disk([side*.058, -.055])
    if extra:
        disk([-side*.068, .016])
    arms = {name: Arm(np.array([a, -.16, .835]), 1.) for name, a in
            (("L", -.21), ("R", .21))}
    return Observation("Insert the coin into the bank slot.",
                       Camera(rgb, depth.astype(np.float32), K, pose), arms, table)


class Gripper:
    def __init__(self, obs, held=.026):
        self.arms = obs.arms
        self.steps = 0
        self.max_steps = 150
        self.held = held

    def proprio(self):
        return self.arms

    def step(self, target):
        self.steps += 1
        self.arms[target.arm] = Arm(target.xyz.copy(), max(self.held, target.opening))
        return False


class SlotTests(TestCase):
    def test_pose_and_orientation_follow_camera_geometry(self):
        for side, coin_angle, slot_angle in [(1, .2, -.12), (-1, -.51, .42), (1, .38, -.61)]:
            plan = slot_plan(scene(coin_angle, slot_angle, side), [])
            self.assertIsNotNone(plan)
            self.assertEqual(plan.arm, "R" if side > 0 else "L")
            np.testing.assert_allclose(plan.pinch[:2], [side*.058, -.055], atol=.002)
            self.assertAlmostEqual(plan.pinch[2], .72, delta=.002)
            np.testing.assert_allclose(plan.rim, [side*.185, .032, .795], atol=.0015)
            self.assertAlmostEqual(plan.slot_yaw, slot_angle, delta=.07)
            self.assertAlmostEqual(plan.coin_yaw, coin_angle, delta=.07)

    def test_incomplete_evidence_and_ambiguous_coins(self):
        for kwargs in (dict(coin=False), dict(hole=False), dict(extra=True),
                       dict(contrast=False), dict(recess=0), dict(slot_span=.021)):
            self.assertIsNone(slot_plan(scene(**kwargs), []), kwargs)
        obs = scene()
        obs.instruction = "Move the box."
        self.assertIsNone(slot_plan(obs, []))
        obs = scene()
        obs.camera.depth[:] = np.nan
        self.assertIsNone(slot_plan(obs, []))
        with self.assertRaises(PlanningError):
            slot_plan(scene(), ['["pick", [], []] released'])

    def test_release_begins_only_after_seating_the_edge(self):
        obs = scene()
        plan = slot_plan(obs, [])
        log = []
        servo = Servo(Gripper(obs), perf_counter(), log)
        finish(servo, obs, plan, approach(servo, obs, plan))
        phases = [m["phase"] for m in log]
        self.assertEqual(phases[-3:], ["insert", "release", "retract"])
        self.assertLess(servo.env.steps, servo.env.max_steps - 32)
        release = log[-2]
        self.assertAlmostEqual(release["yaw"], plan.slot_yaw)
        np.testing.assert_allclose(release["xyz"][:2], plan.rim[:2])
        self.assertGreater(release["xyz"][2], plan.rim[2])
        self.assertLess(release["xyz"][2] - plan.rim[2], plan.pinch[2] - obs.table_z)

    def test_empty_grip_cannot_trigger_transport(self):
        obs = scene()
        plan = slot_plan(obs, ['["pick", [], []] failed: missed'])
        log = []
        servo = Servo(Gripper(obs, held=0.), perf_counter(), log)
        with self.assertRaisesRegex(PlanningError, "not retained"):
            finish(servo, obs, plan, approach(servo, obs, plan))
        self.assertNotIn("transport", [m["phase"] for m in log])
