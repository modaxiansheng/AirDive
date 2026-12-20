"""Check the public per-trial table independently of the live viewer."""
import csv
import statistics
import tempfile
import unittest
from pathlib import Path
from scripts import check_motion_pairs as motion


class MotionComparison(unittest.TestCase):
    def setUp(self):
        self.pairs = motion.read_pairs()

    def test_browser_source(self):
        self.assertEqual(motion.javascript(self.pairs), motion.VIEW.read_text())
        page = (motion.ROOT / "docs/motion.html").read_text()
        self.assertIn('href="motion.html"', (motion.ROOT / "docs/archive.html").read_text())
        self.assertIn('src="motion-data.js"', page)
        self.assertIn('src="motion.js"', page)

    def test_equal_success_sets_and_commands(self):
        self.assertTrue(all(p["A"]["success"] == p["B"]["success"] for p in self.pairs))
        self.assertEqual(sum(p["same"] for p in self.pairs), 195)
        self.assertEqual(sum(p["initial"] for p in self.pairs), 5)

    def test_timeliness(self):
        for j, arm in enumerate("AB"):
            x = motion.summarize(self.pairs, arm)
            self.assertEqual(x["success"], 189)
            self.assertEqual(x["ranked"], (5, 2)[j])
            self.assertEqual(x["first_motion_ms_on_time_success"], (177, 186)[j])
            self.assertEqual(x["task_progress_ms_on_time_success"], (112, 120)[j])
            for k, field in enumerate(("first_motion_ms", "task_progress_ms")):
                times = [p[arm][field] for p in self.pairs]
                q = statistics.quantiles(times, n=100, method="inclusive")[94]
                self.assertAlmostEqual(x[field], q)
                self.assertEqual(round(q, 2), [(101.86, 75.85), (1534.70, 1536.86)][k][j])
            warm = motion.summarize([p for p in self.pairs if not p["initial"]], arm)
            self.assertEqual((warm["n"], warm["cold"], warm["success"]), (195, 0, 185))
            self.assertEqual(round(warm["first_motion_ms"], 2), (101.94, 76.08)[j])

    def test_reject_changed_inputs_and_malformed_trials(self):
        with motion.SOURCE.open() as f:
            data = list(csv.reader(f))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for field, value in (("task", "15"), ("input_sha", "a"*64), ("cold", "0"),
                                 ("first_motion_ms", "nan"), ("task_progress_ms", "-3"),
                                 ("order", "BA"), ("arm", "B")):
                with self.subTest(field=field):
                    rows = [r[:] for r in data]
                    rows[1][rows[0].index(field)] = value
                    with path.open("w", newline="") as handle:
                        csv.writer(handle).writerows(rows)
                    with self.assertRaises(ValueError):
                        motion.read_pairs(path)
