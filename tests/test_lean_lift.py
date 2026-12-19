"""CPU checks for ambiguous X5 contact feedback. No scoring or simulator."""
import unittest
from types import SimpleNamespace as NS

import numpy as np

from airdive_lean.exchange import Block
from airdive_lean.swap import GraspRejected, SwapPolicy, _source_patch

WIDTH, HEIGHT = .035, .04
ORIGIN = (0., 0.)
TABLE = .77


def sensor(top=None):
    h, w = 210, 240
    v, u = np.indices((h, w))
    d = np.full((h, w), .53, np.float32)
    if top is not None:
        d[(np.abs(u-w/2)<10) & (np.abs(v-h/2)<10)] -= top
    t = np.diag([1., -1., -1., 1.])
    t[:3, 3] = [0., 0., TABLE + .53]
    return NS(rgb=np.zeros((h,w,3),np.uint8), depth=d, T=t,
              K=np.array([[320.,0.,w/2],[0.,320.,h/2],[0.,0.,1.]]))


class TestLiftProbe(unittest.TestCase):
    def test_source_height(self):
        for height, status in [(HEIGHT, 'still_on_support'), (HEIGHT+.02, 'raised_surface'),
                               (None, 'occluded')]:
            obs = NS(arms={}, table_z=TABLE, camera=sensor(height))
            report = _source_patch(obs, ORIGIN, WIDTH, HEIGHT, .020)
            self.assertEqual(report['label'], status)

    def drive(self, width=.057, surface=HEIGHT+.020, late_gap=.48, drift=0.):
        src = Block(ORIGIN, 0., WIDTH, HEIGHT)
        dst = Block((.18, 0.), 0., WIDTH, HEIGHT)
        hand = NS(opening=1., xyz=np.zeros(3))
        obs = NS(camera=sensor(surface), table_z=TABLE, arms={'right': hand})
        probes, cmds = [], []
        def record(event, **fields):
            if event=='lift_probe':
                probes.append(fields)
        p = SwapPolicy(lambda:obs, record)
        g = p._transfer(src, dst, TABLE, arm='right')
        reply = None
        try:
            while True:
                msg = g.send(reply)
                cmds.append(msg)
                if msg['op']=='move_pose':
                    hand.xyz = np.array(msg['xyz'])
                    if msg['gripper']==1 and len(probes)==1:
                        hand.opening = late_gap
                        hand.xyz[0] += drift
                    reply = dict(yaw=msg['yaw'])
                elif msg['op']=='grip' and msg['gripper']==1:
                    hand.opening = (width-.0023)/.1091
                    reply = dict(holding=True, width_m=width, opening=hand.opening)
                elif msg['op']=='grip':
                    hand.opening = 1.
                    reply = dict(opening=1.)
                else:
                    reply = dict(reached=True)
        except StopIteration:
            return True, probes, cmds
        except GraspRejected:
            return False, probes, cmds

    def test_probe_before_translation(self):
        for height in (HEIGHT+.020, None):
            ok, probes, cmds = self.drive(surface=height)
            self.assertTrue(ok)
            self.assertEqual(len(probes),2)
            self.assertTrue(all(p['stable'] for p in probes))
            self.assertTrue(np.allclose([p['rise'] for p in probes], [.01,.02]))
            first = next(i for i,m in enumerate(cmds) if m.get('xyz',[0])[0]>.05)
            self.assertGreater(first,4)

    def test_miss_retracts_without_transfer(self):
        for kw in [dict(late_gap=.02),dict(drift=.012),dict(surface=HEIGHT),dict(width=.072)]:
            ok, probes, cmds = self.drive(**kw)
            self.assertFalse(ok)
            self.assertTrue(all(cmd.get('xyz',[0])[0]==0 for cmd in cmds))
            self.assertEqual(cmds[-1]['op'], 'home')

    def test_ordinary_grasp_cost_is_unchanged(self):
        ok, probes, cmds = self.drive(width=.044)
        self.assertTrue(ok)
        self.assertEqual(probes, [])
        self.assertEqual(len(cmds),9)
