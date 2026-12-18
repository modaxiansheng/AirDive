"""Match the public development roster without loading a simulator."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unittest

from scripts.joint_libero import paired_roster, verify_start

ROOT = Path(__file__).resolve().parents[1]


class PairedRosterTests(unittest.TestCase):
    def test_published_order(self):
        jobs = [json.loads(line) for line in paired_roster().splitlines()]
        with (ROOT / "results/frame-combined.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len(rows), len(jobs))
        for i, (entry, receipt) in enumerate(zip(jobs, rows)):
            self.assertEqual(entry["pair"], i // 2)
            self.assertEqual(entry["arm"], receipt["arm"])
            self.assertEqual(entry["mode"], "joint" if receipt["arm"] == "A" else "reuse-ready")
            self.assertEqual(int(receipt["order"]), i % 2 + 1)
            self.assertEqual(entry["job"], dict(variant="base", suite="libero_goal", seed=2026,
                                                task=int(receipt["task"]), episode=int(receipt["episode"])))

    def test_dry_run_and_conflicting_arguments(self):
        cli = [sys.executable, "-B", "-m", "scripts.joint_libero", "--paired"]
        self.assertEqual(subprocess.check_output(cli, cwd=ROOT), paired_roster())
        for flags in (["--mode", "ready"], ["--shard", "0"], ["--stage", "base200"]):
            result = subprocess.run(cli + flags, cwd=ROOT, capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_reset_identity_and_request(self):
        entry = json.loads(paired_roster().splitlines()[0])
        row = dict(job=entry["job"], mode=entry["mode"], instruction="move", instruction_sha="raw",
                   settled_state_sha="state", vision_sha="rgbd", trace={"origin_m": [0., 0., 1.]},
                   budget=300, requests=[sha256(b"move").hexdigest()])
        start = verify_start(row, entry)
        for k in ("instruction_sha", "settled_state_sha", "vision_sha"):
            self.assertNotEqual(start, verify_start(dict(row, **{k: "changed"}), entry))
        for change in (dict(budget=301), dict(mode="ready"), dict(job={}), dict(requests=[]),
                       dict(requests=row["requests"] * 2), dict(instruction="stop")):
            with self.assertRaises(RuntimeError):
                verify_start(dict(row, **change), entry)


if __name__ == "__main__":
    unittest.main()
