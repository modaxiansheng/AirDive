"""Check public launch commands without importing simulators or starting workers."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import sys
from unittest import TestCase
from unittest.mock import patch

from scripts import eval as cli


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


class EvalTests(TestCase):
    def preview(self, *args):
        stream = StringIO()
        with redirect_stdout(stream), patch.object(cli.subprocess, "run") as run:
            self.assertEqual(cli.main([*args, "--dry-run"]), 0)
            run.assert_not_called()
        return shlex.split(stream.getvalue())

    def test_catalog_and_previews(self):
        stream = StringIO()
        with redirect_stdout(stream), patch.object(cli.subprocess, "run") as run:
            self.assertEqual(cli.main(["--list"]), 0)
            run.assert_not_called()
        self.assertEqual(len(stream.getvalue().splitlines()), 16)
        for name, batch in cli.BATCHES.items():
            with self.subTest(name=name):
                self.assertIn(name, stream.getvalue())
                cmd = self.preview(name)
                self.assertEqual(option(cmd, "-m"), batch.module)
                self.assertIn("HF_HUB_OFFLINE=1", cmd)
                self.assertIn("TRANSFORMERS_OFFLINE=1", cmd)
                self.assertTrue((cli.ROOT / (batch.module.replace(".", "/")+".py")).is_file())

    def test_libero_pacing_and_manifests(self):
        for name, expected in (
            ("base40", "base40"), ("base-second", "base_second"),
            ("pro80", "transfer80"), ("pro-rest", "pro_remainder"),
            ("long10", "long90"), ("long-rest", "long90_rest")
        ):
            cmd = self.preview(name, "--model-python", "planner python")
            manifest = Path(option(cmd, "--jobs"))
            self.assertEqual(manifest.name, expected + ".jsonl")
            jobs = [json.loads(line) for line in manifest.read_text().splitlines()]
            self.assertEqual(len(jobs), cli.BATCHES[name].count)
            self.assertEqual(option(cmd, "--python"), "planner python")
            self.assertIn("--paced", cmd)
            self.assertIn("--retry-errors", cmd)

    def test_twin_does_not_require_rosters_for_preview(self):
        for name, roster in (("table32", "table32"), ("twin-a", "twin_a34"), ("twin-b", "twin_b34")):
            cmd = self.preview(name, "--device", "2")
            self.assertEqual(option(cmd, "-m"), "scripts.tick_twin")
            self.assertEqual(Path(option(cmd, "--jobs")).stem, roster)
            self.assertEqual(option(cmd, "--max-plans"), "2")
            self.assertEqual(option(cmd, "--mode"), "stream")
            self.assertIn("--frames", cmd)
            self.assertIn("--retry-errors", cmd)
            self.assertIn("CUDA_VISIBLE_DEVICES=2", cmd)

    def test_target_excludes_transfer_in_registry_order(self):
        def tasks(name):
            cmd = self.preview(name)
            self.assertEqual(option(cmd, "--seed"), "7")
            self.assertEqual(option(cmd, "--split"), "target")
            self.assertEqual(option(cmd, "--max-plans"), "1")
            return [cmd[i+1] for i, arg in enumerate(cmd) if arg == "--task"]

        transfer = tasks("casa-transfer")
        target = tasks("casa-target")
        groups = json.loads((cli.CONFIG / "kitchen_target50.json").read_text())
        self.assertEqual((len(transfer), len(target)), (8, 46))
        self.assertEqual(target, [t for group in groups.values() for t in group if t not in transfer])
        for seed in ("7", "8", "9"):
            cmd = self.preview("casa-feedback", "--seed", seed)
            self.assertEqual(option(cmd, "--seed"), seed)
            self.assertEqual(option(cmd, "--split"), "target")
            self.assertEqual(option(cmd, "--max-plans"), "1")
            self.assertNotIn("--task", cmd)

    def test_plus_has_no_gpu_or_python_worker(self):
        cmd = self.preview("plus56", "--weights", "local model.gguf", "--output", "run",
                           "--llama-server", "local binary")
        self.assertIn("AIRDIVE_LLAMA_SERVER=local binary", cmd)
        self.assertIn(f"AIRDIVE_GGUF={Path('local model.gguf').absolute()}", cmd)
        self.assertIn(f"AIRDIVE_PLUS_OUTPUT={Path('run').absolute()}", cmd)
        self.assertIn("CUDA_VISIBLE_DEVICES=", cmd)
        self.assertIn("LIBGL_ALWAYS_SOFTWARE=1", cmd)
        self.assertIn("LP_NUM_THREADS=2", cmd)
        self.assertNotIn("--model-python", cmd)

    def test_subprocess_uses_interpreters_and_returns_exit_status(self):
        with patch.dict(os.environ, {"AIRDIVE_DEVICE": "3"}), patch.object(cli.subprocess, "run") as run:
            run.return_value.returncode = 6
            status = cli.main(["robosuite", "--output", "runs/with spaces", "--weights", ".",
                               "--sim-python", sys.executable, "--model-python", sys.executable])
            self.assertEqual(status, 6)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0], sys.executable)
            self.assertEqual(option(cmd, "--model-python"), sys.executable)
            self.assertEqual(option(cmd, "--output"), str(Path("runs/with spaces").absolute()))
            self.assertEqual(run.call_args.kwargs["env"]["AIRDIVE_DEVICE"], "3")
            self.assertNotIn("--jobs", cmd)

    def test_reject_wrong_protocol_options_before_startup(self):
        for args in ([], ["base40"], ["aloha", "--dry-run", "--seed", "8"],
                     ["casa-feedback", "--seed", "0"], ["plus56", "--dry-run", "--device", "1"],
                     ["dm-control", "--dry-run", "--llama-server", "unused"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), patch.object(cli.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as err:
                    cli.main(args)
                self.assertEqual(err.exception.code, 2)
                run.assert_not_called()
