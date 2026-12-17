"""Synthetic sensor tests for articulated fixtures and portable objects."""
import unittest
from types import SimpleNamespace

import numpy as np

from airdive.api import Camera, Observation
from airdive_v2 import fixtures


def synthetic_dial(dx=0., dy=0.):
    # A raised, sloping dark bar on a tabletop, viewed from above.
    rgb = np.full((120, 140, 3), 180, np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    depth[54:67, 50:91] -= np.linspace(.034, .058, 41)
    rgb[54:67, 50:91] = 32
    K = np.array([[500., 0., 70.], [0., 500., 60.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [dx, dy, 1.72]
    return Observation('', Camera(rgb, depth, K, T), {}, .72)


class FixtureTests(unittest.TestCase):
    def test_dial_is_located_in_metric_space(self):
        for dx, dy in ((.1, -.24), (-.12, .06)):
            obs = synthetic_dial(dx, dy)
            np.testing.assert_allclose(fixtures.knob(obs), [dx, dy, .766], atol=.002)

    def test_no_movement_for_incomplete_detections(self):
        obs = synthetic_dial()
        obs.camera.depth.fill(np.nan)
        for text in ('push the plate in front of the stove', 'open the middle drawer',
                     'turn on the stove', 'put the wine bottle on the rack',
                     'put the cream cheese in the bowl', 'put the carrots here'):
            self.assertFalse(fixtures.handle(obs, None, text))

    def test_stops_when_dial_switches_on(self):
        moves = []

        def move(arm, xyz, opening, yaw, phase, **kwargs):
            moves.append((phase, opening, yaw))
            servo.done = phase == 'turn dial'

        servo = SimpleNamespace(done=False, move=move)
        self.assertTrue(fixtures.handle(synthetic_dial(), servo, 'turn on the stove'))
        self.assertEqual(moves[-1][0], 'turn dial')
        self.assertEqual(moves[-1][1], 0.)
        self.assertGreater(moves[-1][2], 0.)

    def test_bottle_neck_moves_with_the_observed_points(self):
        row, col = np.indices((60, 20))
        pts = np.stack((row*.00035, col*.002, .15-row*.0022), axis=-1)
        glass = np.full((60, 20, 3), [2, 8, 1]).transpose(2, 0, 1)
        p = fixtures._bottle(pts, glass)
        shift = np.array([.23, -.18, 0.])
        np.testing.assert_allclose(fixtures._bottle(pts + shift, glass), p + shift)
        self.assertGreater(p[2], .10)
        self.assertIsNone(fixtures._bottle(pts, glass * 0))
