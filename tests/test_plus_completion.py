"""Audit both the published totals and the boundaries of the interrupted run."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import verify_plus_completion as report
finally:
    sys.path.pop(0)


class PlusCompletion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = [json.loads(line) for line in report.checked(ROOT, report.ROSTER).splitlines()]
        cls.dev = [r for r in report.table(ROOT, report.PANELS) if r["group"] == "dev"]
        cls.history = report.table(ROOT, report.JOINT)
        cls.raw = report.table(ROOT, report.COMPLETION)

    def test_public_totals(self):
        result = report.verify(ROOT)
        self.assertEqual(result["checkpoint"], {"scored": 262, "technical_error": 1})
        t = result["total"]
        self.assertEqual((t["n"], t["reference_success"], t["success"]), (280, 227, 164))
        self.assertEqual((t["gains"], t["losses"]), (2, 65))
        self.assertEqual((t["no_command"], t["no_motion"], t["hold_only_motion"]), (45, 39, 6))
        self.assertEqual((t["no_progress"], t["view_only"]), (65, 20))
        self.assertEqual((t["called"], t["used"]), (280, 76))
        self.assertNotIn("motion_p95_ms", t)
        initial = result["segments"]["initial"]
        tail = result["segments"]["continuation"]
        self.assertEqual((initial["success"], tail["success"]), (151, 13))
        self.assertEqual((initial["motion_p95_ms"], tail["motion_p95_ms"]), (444.88, 592.20))
        self.assertEqual((initial["progress_p95_ms"], tail["progress_p95_ms"]), (1759.68, 1129.34))
        self.assertEqual(initial["by_start"]["cold"]["n"], 2)
        self.assertEqual(tail["by_start"]["cold"]["n"], 8)
        self.assertEqual(tail["by_start"]["warm"]["n"], 10)

    def test_strata(self):
        m = report.verify(ROOT)["by_change"]
        self.assertEqual({k: v["n"] for k, v in m.items()}, dict.fromkeys(report.CHANGES, 40))
        self.assertEqual({k: v["success"] for k, v in m.items()},
                         dict(background=35, camera=28, language=17, layout=18, light=18,
                              noise=21, robot=27))

    def test_interrupted_position(self):
        self.assertEqual(len(self.history), 263)
        self.assertEqual(self.history[262]["success"], "")
        retry = self.raw[262]
        self.assertEqual((retry["checkpoint_status"], retry["segment"], retry["success"]),
                         ("technical_error", "continuation", "1"))
        corrupt = self.history[:-1] + [dict(self.history[-1], success="0")]
        with self.assertRaises(ValueError):
            report.validate(self.raw, self.jobs, self.dev, corrupt)

    def test_reject_edits_even_if_summary_is_unchanged(self):
        for idx, changes in ((0, {"segment": "continuation"}), (1, {"motion_ms": "67.00"}),
                             (260, {"checkpoint_status": "technical_error"}),
                             (262, {"checkpoint_status": "scored"}), (263, {"position": "263"}),
                             (265, {"reference_success": "2"}), (279, {"task": "0"})):
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                edited = self.raw.copy()
                edited[idx] = dict(edited[idx], **changes)
                report.validate(edited, self.jobs, self.dev, self.history)

    def test_roster_and_panel(self):
        for jobs, panel in ((self.jobs[:-1], self.dev), (self.jobs, self.dev[::-1]),
                            (self.jobs, [dict(self.dev[0], group="new"), *self.dev[1:]])):
            with self.assertRaises(ValueError):
                report.validate(self.raw, jobs, panel, self.history)

    def test_motion_and_command_are_distinct(self):
        drift = next(r for r in self.raw if r["no_command"] == "1" and r["motion_ms"])
        self.assertEqual(report.parse(drift)["first_phase"], "hold")
        with self.assertRaises(ValueError):
            report.parse(dict(drift, first_phase="approach"))
        with self.assertRaises(ValueError):
            report.parse(dict(drift, progress_ms=drift["motion_ms"]))
        absent = next(r for r in self.raw if not r["motion_ms"])
        self.assertIsNone(report.parse(absent)["motion_ms"])
        with self.assertRaises(ValueError):
            report.parse(dict(absent, motion_ms="0"))

    def test_invalid_clocks(self):
        for update in (dict(motion_ms="NaN"), dict(progress_ms="inf"), dict(full_s="-1"),
                       dict(policy_s="0"), dict(progress_ms="0.01"), dict(cold="0")):
            with self.subTest(update=update), self.assertRaises(ValueError):
                report.parse(dict(self.raw[0], **update))

    def test_percentiles_and_deadline_denominator(self):
        self.assertIsNone(report.percentile([None, None], .95))
        self.assertEqual(report.percentile([None, 100, 200], .95), 195)
        r = report.parse(self.raw[0])
        sample = [dict(r, success=1, motion_ms=100., full_s=20.),
                  dict(r, success=1, motion_ms=100.001, full_s=20.001),
                  dict(r, success=0, motion_ms=None, progress_ms=None)]
        m = report.summary(sample)
        self.assertEqual((m["n"], m["motion_100ms_success"], m["full_20s_success"]), (3, 1, 1))

    def test_digest(self):
        with patch.object(Path, "read_bytes", return_value=b"partial\n"):
            with self.assertRaisesRegex(ValueError, "Checksum"):
                report.checked(ROOT, report.COMPLETION)


if __name__ == "__main__":
    unittest.main()
