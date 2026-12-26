"""Exercise the same minimal bundle that is used for the CPU recount release."""
import csv
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("experiments/paper.sha256")
LAUNCHER = Path("reproduce_paper.sh")
INCLUDE = [LAUNCHER, Path("scripts/reproduce_paper.py"), MANIFEST, Path("experiments/REPRODUCE.md"), Path("LICENSE")]


def records(source):
    with source.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class TestPaperRecount(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.bundle = self.work / "unpacked run"
        for path in INCLUDE + [Path(line[66:]) for line in (ROOT / MANIFEST).read_text().splitlines()]:
            target = self.bundle / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        self.env = dict(PATH=os.defpath, HOME=str(self.work), PYTHON=sys.executable, PYTHONOPTIMIZE="2",
                        PYTHONPATH=str(self.work), LC_ALL="C")
        # A Python setup or user import from the unpack location would cause the test to fail.
        (self.work / "sitecustomize.py").write_text("raise SystemExit(98)\n", encoding="utf8")

    def run_copy(self, *args):
        return subprocess.run(["bash", str(self.bundle / LAUNCHER), *args],
                              cwd=self.work, env=self.env, capture_output=True,
                              timeout=180, text=True, encoding="utf8")

    def test_cpu_recount_in_minimal_copy(self):
        proc = self.run_copy("--output", "my output")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = self.work / "my output"
        digest_map = {s[66:]: s[:64] for s in (out / "SHA256SUMS").read_text().splitlines()}
        self.assertEqual(set(digest_map), {"five_policies.tsv", "learned_policies.tsv",
                                          "camera_schedules.tsv", "coverage.tsv", "report.txt"})
        for name, expected in digest_map.items():
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), expected)
        five = records(out / "five_policies.tsv")
        self.assertEqual(len(five), 207)
        self.assertTrue(all(r["ok"] == "ok" and r["published"] == r["recomputed"] for r in five))
        pooled = {r["claim"]: r for r in five}
        self.assertAlmostEqual(float(pooled["look: pool with eight starts per group beats borrowing by"]["raw"]),
                               1.95047784090902, places=10)
        self.assertEqual(pooled["restart: disjoint pool beats borrowing by"]["recomputed"], "1.63 [0.77, 2.56]")
        two = {r["metric"]: r for r in records(out / "learned_policies.tsv")}
        self.assertAlmostEqual(float(two["between the two learned policies"]["estimate"]), 13.88889, places=5)
        self.assertEqual([int(two["both split: " + k]["estimate"]) for k in
                          ("no step", "first image", "overhead")], [91, 124, 129])
        self.assertEqual(len(records(out / "camera_schedules.tsv")), 11)
        coverage = {r["benchmark"]: r for r in records(out / "coverage.tsv")}
        self.assertEqual(sum(int(r["starts"]) for r in coverage.values()), 31330)
        self.assertEqual(coverage["RoboDojo"]["score"], "62.29")
        self.assertEqual(coverage["RoboDojo"]["unresolved_or_interrupted"], "118")
        self.assertEqual(coverage["RoboTwin 2.0"]["unresolved_or_interrupted"], "2")
        self.assertEqual(coverage["LIBERO-90"]["successes"], "4197")
        self.assertFalse(list(self.bundle.rglob("__pycache__")))
        self.assertEqual(proc.stdout.split("Saved tables and report")[0].strip(),
                         (out / "report.txt").read_text().strip())

    def test_missing_or_changed_files_leave_no_partial_result(self):
        for name in ("experiments/five_policies/episodes.csv.gz", "experiments/learned_policies/episodes.csv.gz",
                     "experiments/five_policies/published.tsv", "experiments/coverage/recount.py",
                     "controllers/robodojo/inputs/roster6300.csv", "experiments/paper.sha256"):
            file = self.bundle / name
            original = file.read_bytes()
            for variant in ("missing", "truncated"):
                with self.subTest(name=name, variant=variant):
                    if variant == "missing":
                        file.unlink()
                    else:
                        file.write_bytes(original[:-1])
                    proc = self.run_copy("--output", "new")
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(name.split("/")[-1], proc.stderr)
                    self.assertFalse((self.work / "new").exists())
                    self.assertEqual(proc.stdout, "")
                    file.write_bytes(original)

    def test_no_overwrite_or_redirect(self):
        dest = self.work / "saved"
        dest.mkdir()
        item = dest / "report.txt"
        item.write_text("untouched", encoding="utf8")
        self.assertNotEqual(self.run_copy("--output", str(dest)).returncode, 0)
        self.assertEqual(item.read_text(), "untouched")
        linked = self.bundle / "experiments/coverage/libero90.csv"
        linked.unlink()
        linked.symlink_to(ROOT / linked.relative_to(self.bundle))
        self.assertNotEqual(self.run_copy("--verify-only").returncode, 0)

    def test_row_validator_rejects_duplicate_and_changed_paired_start(self):
        # Bypass the outer integrity check to test structural validation independently.
        for study in ("five_policies", "learned_policies"):
            folder = self.bundle / "experiments" / study
            table = folder / "episodes.csv.gz"
            with gzip.open(table, "rt", newline="", encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            for field in ("eid", "state_hash" if study == "five_policies" else "env_seed"):
                with self.subTest(study=study, field=field):
                    saved = rows[0][field]
                    rows[0][field] = rows[1]["eid"] if field == "eid" else "broken"
                    with gzip.open(table, "wt", newline="", encoding="utf8") as f:
                        writer = csv.DictWriter(f, rows[0].keys())
                        writer.writeheader()
                        writer.writerows(rows)
                    result = subprocess.run([sys.executable, "-IBS", str(folder / "recount.py")],
                                            cwd=self.work, env=self.env, text=True, capture_output=True, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("AssertionError", result.stderr)
                    rows[0][field] = saved


if __name__ == "__main__":
    unittest.main()
