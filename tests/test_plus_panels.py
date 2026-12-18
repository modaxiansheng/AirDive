"""Offline checks for measured data, rewrite rejection, and the bounded hold loop."""
import csv
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.plus_panels.rewrite import simplify
from scripts import plus_panels as panels


class Reports(unittest.TestCase):
    def test_recorded_measures(self):
        rows = panels.load()
        expected = {"dev": (227, 25, 14, 16, 95, 795.72), "new": (223, 31, 22, 24, 105, 864.30)}
        for group, (wins, requests, still, no_segment, fast, p95) in expected.items():
            stats = panels.metrics(rows[group])
            self.assertEqual(stats["scored"], 280)
            self.assertEqual(stats["wins"], wins)
            self.assertEqual(stats["model_requests"], requests)
            self.assertEqual(stats["no_motion"], still)
            self.assertEqual(stats["no_task_segment"], no_segment)
            self.assertEqual(stats["success_with_motion_by_100ms"], fast)
            self.assertAlmostEqual(stats["motion_p95_ms"], p95, places=2)

    def test_bad_input_and_missing_episodes(self):
        with (panels.ROOT / "results/checkpoint/plus-panels.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        jobs = {g: panels.roster(g) for g in panels.GROUPS}
        with self.assertRaises(ValueError):
            panels.validate(rows[:-1], jobs)
        for changes in (dict(uid=rows[1]["uid"]), dict(holds=1, called=0),
                        dict(steps=999), dict(group="new"), dict(motion_ms="nan")):
            with self.assertRaises(ValueError):
                panels.validate([dict(rows[0], **changes), *rows[1:]], jobs)

    def test_rewrite_protocol(self):
        def request(path, payload):
            self.assertEqual(path, "/completion")
            self.assertFalse(payload["cache_prompt"])
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["n_predict"], 64)
            self.assertEqual(payload["seed"], 2026)
            return dict(content="Open the drawer.", model="test",
                        timings=dict(cache_n=0, prompt_n=1, predicted_n=4))

        self.assertEqual(simplify("Slide open the drawer", request)["command"], "open the drawer")
        rejected = simplify("Do not open the drawer", request)
        self.assertEqual(rejected["reason"], "negative")
        self.assertEqual(rejected["command"], rejected["original"])


@unittest.skipUnless(all(find_spec(k) for k in ("numpy", "cv2", "scipy", "PIL")), "Install the core dependencies")
class Controller(unittest.TestCase):
    def test_wrapped_language(self):
        from experiments.plus_panels.strategy import command
        self.assertEqual(command("Put both pots on the stove view 1 2 3 4 5 initstate 0 noise 3"),
                         "put both pots on the stove")
        self.assertEqual(command("Put both pots on the stove"), "put both pots on the stove")

    def test_hold_counts_native_steps_and_stops_at_terminal(self):
        from experiments.plus_panels.episode import hold
        import numpy as np
        for terminal, count in ((False, 3), (True, 1)):
            calls = []
            clock = SimpleNamespace(waiting=False)

            def step(action):
                self.assertTrue(clock.waiting)
                np.testing.assert_array_equal(action, [0] * 6 + [-1])
                calls.append(1)
                return {}, 0, terminal, {}

            env = SimpleNamespace(_env=SimpleNamespace(step=step), _wrapped_images=True, steps=0, max_steps=3)
            servo = SimpleNamespace(env=env, done=False)
            waiting = SimpleNamespace(done=lambda: False, result=lambda: "reply")
            with patch("experiments.plus_panels.episode.libero._sensors", return_value={}):
                self.assertEqual(hold(servo, clock, waiting), "reply")
            self.assertEqual(env.steps, count)
            self.assertEqual(len(calls), count)
            self.assertTrue(servo.done)
            self.assertFalse(clock.waiting)
            self.assertEqual(env._success, terminal)


if __name__ == "__main__":
    unittest.main()
