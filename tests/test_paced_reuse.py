import tempfile
import unittest
from pathlib import Path
from scripts import paced_reuse as p


class TestPacedReuse(unittest.TestCase):
    def test_frozen_asset(self):
        self.assertEqual(p.OUTPUT.read_text(), p.render(p.payload()))
        with tempfile.TemporaryDirectory() as d:
            damaged = Path(d) / "trial.csv"
            damaged.write_bytes(p.SOURCE.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                p.read_rows(damaged)

    def test_clock_and_pairs(self):
        data = p.payload()
        results = data["summary"]
        self.assertEqual([results["all"][k]["solved"] for k in "AB"], [14, 14])
        self.assertEqual([results["all"][k]["timely_solved"] for k in "AB"], [4, 9])
        self.assertEqual([results["warm"][k]["progress_solved"] for k in "AB"], [4, 8])
        self.assertEqual([round(results["all"][k]["motion_p95"], 2) for k in "AB"], [162.01, 151.96])
        self.assertEqual(p.p95([0, 100]), 95)
        rows = data["rows"]
        self.assertTrue(all(0 < r[k] < 200 for r in rows for k in ("first_motion_ms","progress_ms")))
        self.assertEqual(sum(r["strict"] for r in rows), 26)
        self.assertEqual([r["slot"] for r in rows if r["motion_while_holding"]], ["03-B"])
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a["native"], b["native"])
            self.assertEqual(a["strict"], a["holds"] == b["holds"])


if __name__ == "__main__":
    unittest.main()
