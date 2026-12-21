"""Offline tests for shard planning and strict resume without GPU imports."""
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import joint_rerun as jr


class TestJointRerun(unittest.TestCase):
    def test_plan_and_recover(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "runs"
            argv = ["joint_rerun", "--output", str(output)]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(jr.main(), 0)
                self.assertIn("0/10000", out.getvalue())
                self.assertFalse(output.exists())
            broken = output / "base200-0/attempt-0001"
            broken.mkdir(parents=True)
            (broken / "jobs.jsonl").write_text("partial")
            argv.extend(["--stage", "base200", "--shard", "0"])
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                jr.main()
                self.assertIn("attempt-0002", out.getvalue())
            self.assertEqual((broken / "jobs.jsonl").read_text(), "partial")
            argv.append("--audit")
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                self.assertEqual(jr.main(), 1)
                self.assertEqual(json.loads(out.getvalue())["scored"], 0)

    def test_match_published_keys(self):
        refs = jr.reference()
        for pro, expected in [(False, 1905), (True, 6483)]:
            jobs = [jr.key(json.loads(j)) for b in jr.schedule(pro).values() for j in b.splitlines()]
            self.assertEqual(sum(refs[k] for k in jobs), expected)


if __name__ == "__main__":
    unittest.main()
