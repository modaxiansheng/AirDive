"""Offline checks using the checkout only. No third-party simulator imports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/simulator_preflight.py"


class SimulatorPreflightTest(unittest.TestCase):
    def probe(self, *argv, expected=0):
        proc = subprocess.run([sys.executable, "-B", str(SCRIPT), *argv],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              env={"PATH": os.defpath})
        self.assertEqual(proc.returncode, expected, proc.stderr + proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["episodes_run"], 0)
        return report

    def test_dry_run(self):
        for suite, plan in (("base", {"base200": 200, "base1800": 1800}),
                            ("pro", {"pro800": 800, "pro7200": 7200}), ("dojo", None)):
            with self.subTest(suite=suite):
                report = self.probe(suite, "--dry-run")
                self.assertEqual(report["status"], "plan_only")
                self.assertEqual(report.get("schedule"), plan)
                self.assertFalse(report["errors"])

    def test_missing_inputs_block(self):
        for suite, key in (("base", "libero"), ("pro", "libero"), ("dojo", "inventory")):
            with self.subTest(suite=suite):
                report = self.probe(suite, expected=1)
                self.assertEqual(report["status"], "blocked")
                self.assertTrue({key, "checkpoint", "worker"} <= report["errors"].keys())

    def test_multiple_gpus_rejected_for_ranker(self):
        result = self.probe("base", "--device", "0,1", "--dry-run", expected=1)
        self.assertIn("sources", result["errors"])


if __name__ == "__main__":
    unittest.main()
