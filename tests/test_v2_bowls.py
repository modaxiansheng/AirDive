"""Synthetic RGB-D examples. No simulator, saved layouts or weights needed."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from airdive.api import Camera, Observation
from airdive_v2 import bowls


def table_image(offset):
    h, w = 320, 400
    depth = np.ones((h, w), np.float32)
    rgb = np.full((h, w, 3), 160, np.uint8)
    K = np.array([[500., 0, w/2], [0, 500., h/2], [0, 0, 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [*offset, 1.8]
    v, u = np.indices(depth.shape)
    for x, y, height, colour, radius, ring in [
        (-.15, .05, .05, [205, 204, 145], .054, True),
        (.14, -.03, .018, [199, 180, 175], .065, False),
    ]:
        d = np.hypot((u-w/2) * (1-height)/500-x, (h/2-v) * (1-height)/500-y)
        keep = (abs(d-radius) < .0015) if ring else d < radius
        depth[keep] = 1-height
        rgb[keep] = colour
    return Observation('', Camera(rgb, depth, K, T), {}, .8)


class DishTests(unittest.TestCase):
    def test_calibrated_3d_detections_translate(self):
        for dx, dy in [(0., 0.), (.24, -.13)]:
            scene = bowls.locate(table_image((dx, dy)))
            np.testing.assert_allclose(scene['bowl'], [[dx-.15, dy+.05, .85]], atol=.002)
            np.testing.assert_allclose(scene['plate'], [[dx+.14, dy-.03, .818]], atol=.002)

    def test_referent_depends_on_relation(self):
        left, right = np.array([-.1, -.15, .85]), np.array([.1, .15, .85])
        scene = dict(bowl=[left, right], plate=[left+[.1, 0, 0]],
                     ramekin=[left-[.1, 0, 0]], cookie=[right+[.05, .05, 0]])
        self.assertIs(bowls._select(scene, 'bowl between plate and ramekin', .8), left)
        self.assertIs(bowls._select(scene, 'bowl next to cookie box', .8), right)

    def test_paraphrases_retain_roles(self):
        source, target = bowls._parse(
            'Please take the dark bowl beside the biscuit tin and set it onto the saucer.'
        )
        self.assertIn('next to the cookie', source)
        self.assertEqual(target, 'plate')
        source, target = bowls._parse('Move the bowl from the stove onto the cupboard.')
        self.assertIn('stove', source)
        self.assertEqual(target, 'cabinet')
        self.assertIsNone(bowls._parse('Open the upper drawer and put the bowl inside.'))
        self.assertIsNone(bowls._parse('Put the bowl into the drawer of the cabinet and close it.'))

    def test_no_action_without_a_visible_target(self):
        obs = table_image((0., 0.))
        self.assertFalse(bowls.handle(obs, None, 'put the bowl on the stove'))
        self.assertFalse(bowls.handle(obs, None, 'put the milk in the bowl'))
        obs.camera.depth[:] = np.nan
        self.assertFalse(bowls.handle(obs, None, 'put the bowl on the plate'))

    def test_second_view_only_when_needed(self):
        obs = table_image((0., 0.))
        servo = SimpleNamespace(env=object())
        command = 'Move the bowl onto the plate'
        with patch('airdive_v2.view.overhead', return_value=table_image((0., 0.))) as view, \
                patch.object(bowls, 'transfer') as transfer:
            self.assertTrue(bowls.handle(obs, servo, command))
            view.assert_not_called()
            obs.camera.depth[:, 200:] = np.nan
            self.assertTrue(bowls.handle(obs, servo, command))
            view.assert_called_once_with(servo.env, obs)
            self.assertEqual(transfer.call_count, 2)

    def test_rim_offset_and_early_termination(self):
        moves = {}

        def move(arm, xyz, opening, yaw, phase, **kwargs):
            moves[phase] = xyz
            if phase == 'place':
                servo.done = True

        servo = SimpleNamespace(done=False, move=move)
        src, dst = np.array([.03, -.18, .88]), np.array([-.12, .23, .81])
        bowls.transfer(servo, src, dst, side=1)
        np.testing.assert_allclose(moves['place'][:2]-moves['grasp'][:2], (dst-src)[:2])
        self.assertGreater(moves['grasp'][1], src[1])
        self.assertNotIn('release', moves)
