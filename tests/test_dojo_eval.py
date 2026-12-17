"""Launch contract tests with a temporary interpreter stub and no simulation."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import dojo_eval, motion_eval


class DojoEvalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weights = self.root / "model 'x' $HOME"
        self.weights.mkdir()
        self.python = self.root / "python 'env' $PATH"
        self.python.write_text(
            '#!/bin/sh\nprintf "%s\\n" "$PYTHONPATH" "$CUDA_VISIBLE_DEVICES" "$@"\n')
        self.python.chmod(0o700)
        self.job = dict(suite="robodojo", task="stack_blocks", seed=0, episode=0)
        jobs = self.root / "jobs.jsonl"
        jobs.write_text(json.dumps(self.job) + "\n")
        self.out = self.root / "run"
        self.args = ["--weights", str(self.weights), "--jobs", str(jobs), "--output", str(self.out)]

    def test_help_preserves_options_without_startup(self):
        stream = StringIO()
        with patch.object(dojo_eval, "model_launcher") as launcher, redirect_stdout(stream), \
                self.assertRaises(SystemExit) as exc:
            dojo_eval.main(["--help"])
        self.assertEqual(exc.exception.code, 0)
        launcher.assert_not_called()
        for text in ("--jobs", "--weights", "--model-python", "--endpoint", "--mode", "--output",
                     "--size", "--retry-errors", "--max-plans", "--frames", "--fail-fast", "Qwen3.5"):
            self.assertIn(text, stream.getvalue())
        self.assertNotIn("Qwen2.5", stream.getvalue())
        self.assertNotIn(sys.executable, stream.getvalue())

    def test_quoted_paths_strict_protocol_and_inherited_cuda(self):
        root = self.root / "repo 'x' $home"
        with patch.object(dojo_eval, "ROOT", root), \
                dojo_eval.model_launcher(self.python, self.weights) as shim:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-test", PYTHONPATH="unrelated")
            args = ["-u", "-m", "airdive.qwen", str(self.weights)]
            result = subprocess.run([shim, *args], env=env, text=True, check=True, capture_output=True)
            self.assertEqual(result.stdout.splitlines(),
                             [str(root), "GPU-test", "-B", "-u", "-m", "scripts.dojo_vlm", str(self.weights)])
            for bad in ([], args[:-1], [*args, "extra"], ["-B", *args[1:]], ["-u", "-c", *args[2:]],
                        [*args[:2], "other", args[3]], [*args[:3], str(self.root)]):
                proc = subprocess.run([shim, *bad], env=env, capture_output=True)
                self.assertEqual(proc.returncode, 2)
                self.assertFalse(proc.stdout)
        self.assertFalse(Path(shim).parent.exists())
        self.assertTrue(self.python.is_file())
        self.assertTrue(self.weights.is_dir())

    def test_real_argument_parser_and_worker_override(self):
        run = motion_eval.run
        original = run.rollout
        paths = []
        model = Mock(info={"model": "local"})

        def frozen(weights, shim, size):
            paths.append(Path(shim))
            self.assertEqual((weights, size), (self.weights, 336))
            self.assertTrue(paths[-1].is_file())
            self.assertIs(run.rollout, motion_eval.rollout)
            return model

        args = [*self.args, "--model-python=" + str(self.python), "--mode", "serial", "--size", "336",
                "--max-plans", "2", "--frames", "--fail-fast", "--retry-errors"]
        data = dict(result=dict(success=False), steps=0, seconds=.1, plans=[])
        with patch.object(run, "FrozenQwen", frozen), patch.object(run, "one", return_value=data) as one, \
                redirect_stdout(StringIO()):
            dojo_eval.main(args)
        job, planner, options, _ = one.call_args.args
        self.assertEqual(job, self.job)
        self.assertIs(planner, model)
        self.assertTrue(options.frames and options.retry_errors and options.fail_fast)
        self.assertEqual((options.mode, options.max_plans), ("serial", 2))
        self.assertIs(run.rollout, original)
        model.close.assert_called_once()
        self.assertFalse(paths[0].parent.exists())

    def test_default_interpreter_and_cleanup_on_failure(self):
        run = motion_eval.run
        argv = sys.argv
        paths = []

        def fail(weights, shim, size):
            paths.append(Path(shim))
            self.assertIn("exec " + dojo_eval.shlex.quote(sys.executable) + " -B", paths[-1].read_text())
            raise RuntimeError("worker failed")

        with patch.object(run, "FrozenQwen", fail), self.assertRaisesRegex(RuntimeError, "worker failed"):
            dojo_eval.main(self.args)
        self.assertIs(sys.argv, argv)
        self.assertFalse(paths[0].parent.exists())
        self.assertTrue(self.weights.is_dir())

    def test_invalid_argument_stops_before_worker_startup(self):
        with patch.object(dojo_eval, "model_launcher") as launcher, redirect_stderr(StringIO()), \
                self.assertRaises(SystemExit) as exc:
            dojo_eval.main([*self.args, "--max-plans", "0"])
        self.assertEqual(exc.exception.code, 2)
        launcher.assert_not_called()
