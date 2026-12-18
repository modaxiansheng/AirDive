"""Regression tests for the public paired-controls table."""
import json
import unittest

from scripts import verify_controls as controls


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(controls.TABLE.read_text(encoding="utf-8"))

    def test_paired_differences(self):
        panels = controls.verify(self.rows)
        for panel in panels.values():
            self.assertEqual((panel["trials_per_arm"], panel["warm_groups"]), (6, 5))
        self.assertEqual(list(panels["base"]["successes"].values()), [4] * 6)
        self.assertEqual(list(panels["pro"]["successes"].values()), [4] * 5 + [1])
        base = panels["base"]["warm_live_minus_control"]["barrier"]
        pro = panels["pro"]["warm_live_minus_control"]
        self.assertEqual(base["first_motion_ms"], {"pairs": 5, "median": -71.686811})
        self.assertEqual(pro["barrier"]["task_progress_ms"], {"pairs": 4, "median": -33.649366})
        self.assertEqual(pro["pose"]["first_motion_ms"], {"pairs": 2, "median": 8.024508})
        self.assertEqual(pro["pose"]["full_s"], {"pairs": 5, "median": 3.120036})

    def test_exclude_entire_cold_group(self):
        before = controls.verify(self.rows)
        for row in self.rows:
            if row["index"] == 0 and not row["cold"]:
                row["full_s"] += 100
        self.assertEqual(controls.verify(self.rows), before)

    def test_missing_event_does_not_erase_other_metrics_or_scores(self):
        before = controls.verify(self.rows)["base"]
        for row in self.rows:
            if row["panel"] == "base" and row["arm"] == "live":
                row.update(no_progress=True, task_progress_ms=None)
        after = controls.verify(self.rows)["base"]
        self.assertEqual(before["successes"], after["successes"])
        compare = after["warm_live_minus_control"]["barrier"]
        self.assertEqual(compare["task_progress_ms"], {"pairs": 0, "median": None})
        self.assertEqual(compare["first_motion_ms"]["pairs"], 5)
        self.assertEqual(compare["full_s"]["pairs"], 5)

    def test_reject_corrupt_rows(self):
        with self.assertRaises(ValueError):
            controls.verify(self.rows[:-1])
        for key, value in (("arm", "pose"), ("ordinal", 1), ("index", 2), ("cold", False),
                           ("task", 999), ("input_sha256", "f" * 64), ("success", 1),
                           ("first_motion_ms", -1), ("no_progress", True), ("full_s", 0.001),
                           ("task_progress_ms", float("nan")), ("full_s", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                controls.verify([dict(self.rows[0], **{key: value}), *self.rows[1:]])
