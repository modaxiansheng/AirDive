"""Run the public score entry point as a user would, with no imported project modules."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CMD = [sys.executable, "-IBS", str(ROOT / "scripts/reproduce_scores.py")]


class ReproduceScoresTest(unittest.TestCase):
    def test_offline_json(self):
        with tempfile.TemporaryDirectory() as elsewhere:
            result = subprocess.run(CMD + ["--json"], cwd=elsewhere, capture_output=True,
                                    text=True, check=True)
        scores = json.loads(result.stdout)
        totals = scores["episode_scores"]
        self.assertEqual(totals["LIBERO Base / Joint"]["wins"], 1905)
        self.assertEqual(totals["LIBERO-PRO / Joint"]["starts"], 8000)
        self.assertEqual(totals["LIBERO-Plus / Joint"]["wins"], 164)
        self.assertEqual(scores["joint_long_first_ten_by_task"], [10, 9, 8, 10, 6, 10, 10, 9, 5, 8])
        if (ROOT / "docs/paper/AirDive-TR-sources.zip").exists():
            report = scores["report"]
            self.assertEqual(report["RoboDojo_development"]["P"]["raw"]["wins"], 35)
            self.assertEqual(report["paired_view_diagnostic"]["A"]["both_masks_stable"]["wins"], 10)

    def test_modified_input_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "base-paired.csv").write_text("altered\n", encoding="ascii")
            result = subprocess.run(CMD + ["--root", folder, "--json"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Score audit failed: base-paired.csv", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
