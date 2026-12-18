"""Offline regression tests. No model, GPU, simulator or dataset required."""
import json
import unittest

import numpy as np

from airdive_joint import libero_pose_guard as guard, libero_overlap as shared, revision
from airdive_joint.runner import policy, episode, snapshot, telemetry
from scripts import libero_overlap as original
from scripts.joint_libero import roster, code_hash


class JointLiberoTests(unittest.TestCase):
    def test_schedules(self):
        for stage, size in (("base200", 200), ("base1800", 1800),
                            ("pro800", 800), ("pro7200", 7200)):
            jobs = set()
            for shard in range(7):
                data = roster("joint", stage, shard)
                self.assertEqual(roster("ready", stage, shard), data)
                if stage.startswith("base"):
                    self.assertEqual(roster("pose", stage, shard), data)
                for line in data.splitlines():
                    job = json.loads(line)
                    self.assertEqual(job["seed"], 2026)
                    self.assertEqual(job["episode"] in range(8, 13), stage in ("base200", "pro800"))
                    jobs.add(tuple(sorted(job.items())))
            self.assertEqual(len(jobs), size)
        self.assertNotEqual(code_hash("joint"), code_hash("pose"))
        self.assertNotEqual(code_hash("joint"), code_hash("ready"))

    def test_refuse_invalid_experiments(self):
        with self.assertRaises(ValueError):
            roster("pose", "pro800", 0)
        with self.assertRaises(ValueError):
            roster("joint", "wait200", 1)
        with self.assertRaises(RuntimeError):
            episode({}, None, "pose")

    def test_dispatch_and_restoration(self):
        for mode in ("joint", "pose", "joint"):
            dispatch = original if mode == "pose" else shared
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with policy(mode, dict(events=[], checkpoint={})):
                    self.assertIs(snapshot._episode, dispatch.episode)
                    for module in (telemetry, snapshot, guard.stride, guard.stride.first):
                        self.assertIs(module.original, dispatch)
                    self.assertIs(shared.preview_fallback, revision.inspect if mode == "joint" else None)
                    raise RuntimeError("stop")
            self.assertIsNone(shared.preview_fallback)
            self.assertIsNone(shared.dispatch_fallback)
            self.assertIs(snapshot._episode, shared.episode)

    def test_disconnected_obstacle_survives_wrist_filter(self):
        origin = np.zeros(3)
        wrist = np.array([[0, 0, z] for z in (.050, .055, .060)])
        obstacle = np.array([[.02, 0, z] for z in (.000, .001, .002)])
        cloud, removed = guard.external(np.vstack((wrist, obstacle)), origin)
        self.assertEqual(removed, 3)
        np.testing.assert_array_equal(cloud, obstacle)
        self.assertTrue(guard.stride.blocked(cloud, origin, np.array([.08, 0, 0])))
        self.assertEqual(guard.external(obstacle, origin)[1], 0)

    def test_refuse_ambiguous_recovery(self):
        phrase = "close the bottom drawer with the bowl"
        self.assertTrue(revision.eligible(phrase, ["fixtures"], 0))
        self.assertFalse(revision.eligible("do not " + phrase, ["fixtures"], 0))
        self.assertFalse(revision.eligible(phrase, ["fixtures", "bowls"], 0))


class ReadyTraceTests(unittest.TestCase):
    def test_late_reply_and_withdrawn_visual_match(self):
        from airdive_joint.physical import check_ready

        row = dict(ready_only=True, holds=0, mode="ready", post_control_wait_ms=10.,
                   control_end_ms=90., policy_s=.1, request_start_ms=1.,
                   model_ready_ms=98., decision_ms=20., decision="fixed_pending",
                   model_used_for_dispatch=False, model=None, shadow_model={"route": "bowls"},
                   dispatch_order=["groceries", "bowls", "fixtures", "compound"],
                   attempted=["fixtures", "groceries"], probe={"withdrawn": "fixtures"})
        check_ready(row)
        check_ready(dict(row, mode="reuse-ready"))
        for key, bad in (("holds", 1), ("mode", "joint"), ("dispatch_order", ["bowls"]),
                         ("post_control_wait_ms", 0), ("attempted", ["groceries"]),
                         ("model_used_for_dispatch", True), ("model_ready_ms", 110.)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_ready(dict(row, **{key: bad}))
        ranked = dict(row, decision="ranked", model_ready_ms=19., shadow_model=None,
                      model_used_for_dispatch=True, model={"scores": dict(A=.1, B=.4, C=.3, D=.2)},
                      dispatch_order=["bowls", "fixtures", "compound", "groceries"],
                      attempted=["fixtures", "bowls"])
        check_ready(ranked)
        with self.assertRaisesRegex(ValueError, "early-ranking"):
            check_ready(dict(ranked, model_ready_ms=21.))


if __name__ == "__main__":
    unittest.main()
