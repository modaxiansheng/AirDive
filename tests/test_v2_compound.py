"""Small analytic scenes to check language binding and metric transfers."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from airdive.api import Camera, Observation
from airdive_v2 import compound


def _scene(dx, dy):
    depth = np.ones((300, 400), dtype=float)
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    r, c = np.indices(depth.shape)
    K = np.array([[450., 0., 200.], [0., 450., 150.], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]
    T[:3, 3] = [dx, dy, 1.8]
    for x, y, z, radius, color in [
        (-.12, .1, .12, .048, [220, 220, 220]),
        (-.05, -.14, .10, .046, [210, 200, 60]),
        (.14, -.19, .02, .068, [160, 120, 120]),
        (.12, .22, .02, .068, [160, 120, 120]),
    ]:
        d = np.hypot((r-150)*(1-z)/450-x, (c-200)*(1-z)/450-y)
        ring = abs(d-radius) < .002
        depth[ring] = 1-z
        rgb[ring] = color
    return Observation("", Camera(rgb, depth, K, T), {}, .8)


class CompoundTests(unittest.TestCase):
    def test_mug_identity_and_side_follow_rgbd(self):
        for dx, dy in [(0., 0.), (.08, -.14)]:
            obs = _scene(dx, dy)
            with patch.object(compound, "overhead", return_value=obs), \
                 patch.object(compound, "_carry", return_value=True) as move:
                text = "put the white mug on the left plate and yellow mug on the right plate"
                handled = compound.handle(obs, SimpleNamespace(env=None, done=False), text)
                self.assertTrue(handled)
                first, second = [call.args for call in move.call_args_list]
                np.testing.assert_allclose(first[1][1], dy+.1, atol=.003)
                np.testing.assert_allclose(second[1][1], dy-.14, atol=.003)
                np.testing.assert_allclose(first[4]-first[1], [.26, -.29], atol=.004)
                np.testing.assert_allclose(second[4]-second[1], [.17, .36], atol=.004)
                move.reset_mock()
                text = "put the yellow and white mug on the left plate and white mug on the right plate"
                compound.handle(obs, SimpleNamespace(env=None, done=False), text)
                first, second = [call.args for call in move.call_args_list]
                np.testing.assert_allclose(first[1][1], dy-.14, atol=.003)
                np.testing.assert_allclose(second[1][1], dy+.1, atol=.003)

    def test_empty_grip_does_not_transport(self):
        phases = []
        env = SimpleNamespace(proprio=lambda: {"right": SimpleNamespace(opening=0.)})
        servo = SimpleNamespace(env=env, done=False,
                                move=lambda *a, **kw: phases.append(a[4]))
        self.assertFalse(compound._carry(servo, [0., .12], .86, 0., [.09, .07], 1., .9))
        self.assertNotIn("transport", phases)
        self.assertEqual(phases[-1], "clear")

    def test_handle_retreat_clears_before_retracting(self):
        path = {}
        env = SimpleNamespace(proprio=lambda: {"right": SimpleNamespace(opening=.2)})
        servo = SimpleNamespace(env=env, done=False,
                                move=lambda *a, **kw: path.update({a[4]: a[1]}))
        offset = np.array([0., -.06])
        self.assertTrue(compound._carry(servo, [.16, .02], .92, 0.,
                                       np.array([-.1, .14]), 1.1, .95, retreat=offset))
        np.testing.assert_allclose(path["unhook"]-path["release"], [*offset, 0.])
        np.testing.assert_allclose(path["retract"]-path["unhook"], [0., 0., .15])

    def test_unsupported_or_missing(self):
        obs = _scene(0., 0.)
        self.assertFalse(compound.handle(obs, None, "turn on the stove"))
        self.assertFalse(compound.handle(obs, None, "put the book in the caddy"))
        obs.camera.depth.fill(1.)
        self.assertFalse(compound.handle(obs, None, "put the white mug on the plate"))
        obs.camera.depth.fill(np.nan)
        self.assertFalse(compound.handle(obs, None, "put the yellow mug in microwave and close"))
