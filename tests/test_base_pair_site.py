"""Offline checks for the matched LIBERO Base chart."""
import csv
import json
import unittest
from pathlib import Path

from scripts import base_pair_site as site, base_pairs as pairs

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "base-paired.csv"


class BaseChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TABLE.open(encoding="utf-8", newline="") as f:
            cls.raw = pairs.check_table(csv.DictReader(f))
        cls.js = (ROOT / "docs" / "base-paired.js").read_text(encoding="utf-8")
        cls.rows = json.loads(cls.js.removeprefix(site.PREFIX).removesuffix(";\n"))

    def test_rebuild_and_order(self):
        self.assertEqual(site.render(TABLE), self.js)
        self.assertEqual([r[0] for r in self.rows], list(range(2000)))
        for x in self.raw:
            s = ("libero_spatial", "libero_object", "libero_goal", "libero_10").index(x["suite"])
            r = self.rows[s * 500 + x["task"] * 50 + x["episode"]]
            self.assertEqual(len(r), 13)
            for v, name in enumerate(("original", "pose", "joint")):
                self.assertEqual(r[1] >> v & 1, x[name + "_success"])
                self.assertEqual(r[2+v], x[name + "_motion_ms"])
                if v:
                    self.assertEqual(r[4+v], x[name + "_progress_ms"])
                self.assertEqual(r[7+v], x[name + "_full_s"])
                self.assertEqual(r[10+v], x[name + "_startup_s"])

    def test_percentiles_and_deadlines(self):
        for v, expected in enumerate(((408.07, 17, 1624, 1836, 1830),
                                      (73.36, 1, 1803, 1838, 1833),
                                      (101.83, 0, 1805, 1904, 1893))):
            wins = [r for r in self.rows if r[1] & (1 << v)]
            motion = [r[2+v] for r in self.rows]
            self.assertEqual((round(pairs.quantile(motion), 2), motion.count(None),
                              sum(r[2+v] is not None and r[2+v] <= 100 for r in wins),
                              sum(r[7+v] <= 20 for r in wins),
                              sum(r[7+v] + r[10+v] <= 20 for r in wins)), expected)
            if v:
                times = [r[4+v] for r in self.rows]
                self.assertEqual((round(pairs.quantile(times), 2), times.count(None),
                                  sum(r[4+v] is not None and r[4+v] <= 100 for r in wins)),
                                 (1301.73, 10, 1168) if v == 1 else (1520.19, 3, 1165))

    def test_gains_and_regressions(self):
        lost = [r[0] for r in self.rows if r[1] & 5 == 1]
        self.assertEqual(lost, [555, 872, 1268])
        change = {t: sum(((r[1] >> 2) & 1) - (r[1] & 1)
                         for r in self.rows[t*50:t*50+50]) for t in range(40)}
        self.assertEqual({k: v for k, v in change.items() if v}, {25: 10, 33: 30, 39: 22})

    def test_reject_invalid_data(self):
        with self.assertRaises(ValueError):
            pairs.check_table(self.raw[:200])
        with self.assertRaises(ValueError):
            pairs.check_table([self.raw[0]] * 2, complete=False)
        for patch in ({"joint_full_s": "NaN"}, {"pose_no_motion": 1},
                      {"seed": 0}, {"joint_success": 3}, {"extra": "field"}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                pairs.validate({**self.raw[0], **patch})


if __name__ == "__main__":
    unittest.main()
