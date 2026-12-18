"""Regression checks for the Goal 5 ABBA export."""
import unittest
from unittest.mock import Mock

from scripts import verify_action_abba as abba


class ActionABBATests(unittest.TestCase):
    def test_native_and_deadlines(self):
        result = abba.report()
        for name, n, hits in (("all", 12, 10), ("warm", 10, 8)):
            panel = result[name]
            self.assertEqual((panel["trials"], panel["starts"]), (2 * n, n // 2))
            for arm in "AB":
                stats = panel[arm]
                self.assertEqual((stats["native"], stats["calls"]), (hits, n))
                self.assertEqual(stats["ranked"], n if arm == "A" else 0)
                for metric in ("motion_success_by_100ms", "progress_success_by_100ms"):
                    self.assertEqual(stats[metric], hits if arm == "B" else 0)
        self.assertEqual([result["all"][k]["holds"] for k in "AB"], [37, 0])
        matches = result["all"]["matching_blocks"]
        for k in ("input_sha256", "score_sha256", "first_target_sha256", "native", "selected"):
            self.assertEqual(matches[k], 6)
        for k in ("dispatch_order", "first_task_command_sha256", "nonhold_sha256"):
            self.assertEqual(matches[k], 0)

    def test_per_start_repeats_then_paired_median(self):
        result = abba.report()
        warm = result["warm"]["medians_of_block_means"]
        motion = warm["first_motion_ms"]
        self.assertAlmostEqual(motion["A"], 156.13061376)
        self.assertAlmostEqual(motion["B"], 77.53111608)
        self.assertAlmostEqual(motion["B_minus_A"], -77.51196437)
        self.assertNotAlmostEqual(motion["B_minus_A"], motion["B"] - motion["A"])
        self.assertAlmostEqual(warm["task_progress_ms"]["B_minus_A"], -77.51107961)
        self.assertEqual(warm["task_progress_ms"]["faster_B"], 5)
        self.assertEqual(result["all"]["medians_of_block_means"]["first_motion_ms"]["faster_B"], 6)

    def test_ignore_entire_cold_block_only_for_warm(self):
        rows = abba.read_rows()
        for r in rows[:4]:
            r["native"] = 0
        blocks = abba.validate(rows)
        self.assertEqual(abba.summarize(blocks[1:]), abba.report()["warm"])
        self.assertNotEqual(abba.summarize(blocks), abba.report()["all"])

    def test_file_digest(self):
        file = Mock()
        file.read_bytes.return_value = abba.SOURCE.read_bytes() + b"\n"
        with self.assertRaises(ValueError):
            abba.read_rows(file)

    def test_reject_bad_clock_schedule_or_identity(self):
        rows = abba.read_rows()
        with self.assertRaises(ValueError):
            abba.validate(rows[:-1])
        for i, key, value in (
            (0, "episode", 8), (0, "block", 2), (0, "arm", "B"), (2, "ordinal", 1),
            (1, "input_sha256", "a" * 64), (0, "record_sha256", rows[1]["record_sha256"]),
            (0, "first_motion_ms", float("nan")), (0, "task_progress_ms", 1),
            (1, "checked_ms", None), (1, "holds", 1), (1, "ranked", 1), (0, "calls", 0),
            (1, "cold", 1), (1, "native", 2), (2, "steps", 301), (2, "full_s", 0.1)
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                abba.validate(rows[:i] + [dict(rows[i], **{key: value})] + rows[i+1:])


if __name__ == "__main__":
    unittest.main()
