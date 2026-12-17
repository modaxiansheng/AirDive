"""Check public launch commands without importing simulators or starting workers."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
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
        self.assertEqual(len(stream.getvalue().splitlines()), 17)
        for name, batch in cli.BATCHES.items():
            with self.subTest(name=name):
                self.assertIn(name, stream.getvalue())
                cmd = self.preview(name)
                self.assertEqual(option(cmd, "-m"), batch.module)
                self.assertIn("HF_HUB_OFFLINE=1", cmd)
                self.assertIn("TRANSFORMERS_OFFLINE=1", cmd)
                self.assertTrue((cli.ROOT / (batch.module.replace(".", "/")+".py")).is_file())

    def test_plus_grid_selects_one_roster_in_the_worker(self):
        for name, roster in (("plus56", "stratified56"), ("plus280", "plus280")):
            cmd = self.preview(name)
            self.assertIn(f"AIRDIVE_PLUS_ROSTER={roster}", cmd)
            self.assertIn("CUDA_VISIBLE_DEVICES=", cmd)
            self.assertEqual(len(cli.roster(cli.BATCHES[name])), cli.BATCHES[name].count)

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

    def test_cpu_tail_catalog_and_environment(self):
        stream = StringIO()
        with redirect_stdout(stream):
            self.assertEqual(cli.main(["--list", "--cpu-tail"]), 0)
        self.assertEqual([line.split()[:2] for line in stream.getvalue().splitlines()],
                         [["pro-rest", "62"], ["casa-target", "4"]])
        for name, module in (("pro-rest", "scripts.cpu_transfer"), ("casa-target", "scripts.cpu_kitchen")):
            with self.subTest(name=name), patch.dict(os.environ, {
                    "AIRDIVE_DEVICE": "1", "CUDA_VISIBLE_DEVICES": "1", "MUJOCO_EGL_DEVICE_ID": "7",
                    "__EGL_VENDOR_LIBRARY_FILENAMES": "custom Mesa.json"}):
                cmd = self.preview(name, "--cpu-tail", "--model-python", "local python")
                self.assertEqual(option(cmd, "-m"), module)
                self.assertTrue((cli.ROOT / (module.replace(".", "/") + ".py")).is_file())
                for value in ("AIRDIVE_DEVICE=cpu", "CUDA_VISIBLE_DEVICES=", "LIBGL_ALWAYS_SOFTWARE=1",
                              "LP_NUM_THREADS=1", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                              "MKL_NUM_THREADS=1", "MUJOCO_GL=egl", "PYOPENGL_PLATFORM=egl",
                              "__EGL_VENDOR_LIBRARY_FILENAMES=custom Mesa.json",
                              "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1"):
                    self.assertIn(value, cmd)
                self.assertNotIn("MUJOCO_EGL_DEVICE_ID=7", cmd)
                self.assertEqual(cmd[:3], ["env", "-u", "MUJOCO_EGL_DEVICE_ID"])
                self.assertEqual(option(cmd, "--python" if name == "pro-rest" else "--model-python"),
                                 "local python")

    def test_cpu_tail_preserves_full_roster_order_and_identity(self):
        def jobs(cmd):
            return [json.loads(s) for s in Path(option(cmd, "--jobs")).read_text().splitlines()]

        def tasks(cmd):
            return [cmd[i+1] for i, v in enumerate(cmd) if v == "--task"]

        pro = self.preview("pro-rest")
        tail = self.preview("pro-rest", "--cpu-tail")
        self.assertEqual((len(jobs(pro)), len(jobs(tail))), (80, 62))
        self.assertEqual(jobs(tail), jobs(pro)[-62:])
        self.assertTrue({"--mesa", "--paced", "--retry-errors"}.issubset(tail))
        self.assertNotIn("--mesa", pro)
        casa = self.preview("casa-target")
        tail = self.preview("casa-target", "--cpu-tail")
        self.assertEqual((len(tasks(casa)), len(tasks(tail))), (46, 4))
        self.assertEqual(tasks(tail), tasks(casa)[-4:])
        self.assertEqual(tasks(tail), ["SeparateFreezerRack", "WaffleReheat",
                                       "WashFruitColander", "WeighIngredients"])
        self.assertEqual([option(tail, key) for key in ("--split", "--seed", "--max-plans")],
                         ["target", "7", "1"])

    def test_subprocess_uses_interpreters_and_returns_exit_status(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {"AIRDIVE_DEVICE": "3"}), \
                patch.object(cli.subprocess, "run") as run:
            out = Path(root) / "with spaces"
            run.return_value.returncode = 6
            status = cli.main(["robosuite", "--output", str(out), "--weights", ".",
                               "--sim-python", sys.executable, "--model-python", sys.executable])
            self.assertEqual(status, 6)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0], sys.executable)
            self.assertEqual(option(cmd, "--model-python"), sys.executable)
            self.assertEqual(option(cmd, "--output"), str(out))
            self.assertEqual(run.call_args.kwargs["env"]["AIRDIVE_DEVICE"], "3")
            self.assertNotIn("--jobs", cmd)

    def test_reject_wrong_protocol_options_before_startup(self):
        for args in ([], ["base40"], ["aloha", "--dry-run", "--seed", "8"],
                     ["casa-feedback", "--seed", "0"], ["plus56", "--dry-run", "--device", "1"],
                     ["base40", "--dry-run", "--device", "1,2"],
                     ["base40", "--dry-run", "--egl-device", "-1"],
                     ["table32", "--dry-run", "--egl-device", "0"],
                     ["plus56", "--dry-run", "--egl-device", "0"],
                     ["base40", "--dry-run", "--cpu-tail"],
                     ["pro-rest", "--dry-run", "--cpu-tail", "--device", "1"],
                     ["casa-target", "--dry-run", "--cpu-tail", "--egl-device", "0"],
                     ["casa-target", "--dry-run", "--cpu-tail", "--seed", "9"],
                     ["--cpu-tail", "--check-run", "."],
                     ["base40", "--check-run", "."], ["--list", "--check-run", "."],
                     ["dm-control", "--dry-run", "--llama-server", "unused"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), patch.object(cli.subprocess, "run") as run:
                with self.assertRaises(SystemExit) as err:
                    cli.main(args)
                self.assertEqual(err.exception.code, 2)
                run.assert_not_called()

    def test_preview_uses_separate_cuda_and_egl_indices(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"MUJOCO_EGL_DEVICE_ID": "7"}):
            out = Path(folder) / "preview"
            cmd = self.preview("base40", "--device", "3", "--egl-device", "1", "--output", str(out))
            self.assertIn("AIRDIVE_DEVICE=3", cmd)
            self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", cmd)
            self.assertIn("MUJOCO_EGL_DEVICE_ID=1", cmd)
            self.assertIn("MUJOCO_EGL_DEVICE_ID=7", self.preview("aloha", "--device", "2"))
            self.assertTrue(any(s.startswith("PYTHONPATH=" + str(cli.ROOT)) for s in cmd))
            self.assertFalse(out.exists())


class RunTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.jobs = cli.roster(cli.BATCHES["base40"])
        self.config = self.folder / "config.json"
        self.args = ["base40", "--device", "3", "--output", temp.name, "--weights", ".",
                     "--model-python", sys.executable, "--resume"]

    def schedule(self, jobs, **kwargs):
        cfg = dict(device="3", model=str(Path.cwd()), jobs=jobs)
        self.config.write_text(json.dumps({**cfg, **kwargs}))

    def save(self, job, **kwargs):
        path = self.folder / (cli.trial_id(job) + ".json")
        path.write_text(json.dumps(dict(job=job, **kwargs)))
        return path

    def sample(self, index=0, **overrides):
        row = dict(steps=1, budget=2, policy_s=.2, full_s=.5, first_motion_ms=20,
                   first_command_ms=5, result=dict(success=False),
                   moves=[dict(at_step=0, steps=1, start_ms=5, end_ms=150)])
        return self.save(self.jobs[index], **{**row, **overrides})

    def check(self, status=0):
        stream = StringIO()
        with redirect_stdout(stream), patch.object(cli.subprocess, "run") as worker:
            self.assertEqual(cli.main(["--check-run", str(self.folder)]), status)
            worker.assert_not_called()
        return json.loads(stream.getvalue())

    def rejected(self, *args):
        with redirect_stderr(StringIO()), patch.object(cli.subprocess, "run") as worker:
            with self.assertRaises(SystemExit) as error:
                cli.main(list(args))
            self.assertEqual(error.exception.code, 2)
            worker.assert_not_called()

    def test_zero_motion_failures_count_without_surrogate_latency(self):
        self.schedule(self.jobs[:4])
        self.sample(0, result=dict(success=True))
        self.sample(1, first_motion_ms=120)
        for i, steps in ((2, 0), (3, 2)):
            self.sample(i, steps=steps, holds=steps, moves=[], first_command_ms=None, first_motion_ms=None)
        report = self.check()
        self.assertEqual(report["device"], "3")
        self.assertEqual(report["success_pct"], 25.)
        self.assertEqual(report["no_motion"], 2)
        self.assertEqual(report["first_motion_p95_ms"], 115.)

    def test_incomplete_report_distinguishes_missing_invalid_and_runtime_errors(self):
        self.schedule(self.jobs[:5])
        self.sample(0, result=dict(success=True))
        self.save(self.jobs[1], error="reset failed")
        self.sample(2).write_text("{")
        self.sample(3, result=dict(success=1))
        report = self.check(1)
        self.assertEqual([report[k] for k in ("completed", "missing", "invalid", "errors")], [1, 1, 2, 1])
        self.assertIsNone(report["success_pct"])
        self.assertEqual(report["first_motion_p95_ms"], 20)

    def test_invalid_trajectory_and_motion_are_never_imputed(self):
        self.schedule(self.jobs[:1])
        for changes in (dict(first_motion_ms=201), dict(first_motion_ms=2), dict(first_motion_ms=True),
                        dict(first_motion_ms=float("nan")), dict(first_motion_m=.0009), dict(steps=2),
                        dict(moves=[]), dict(motion=dict(ms=20, step=1, displacement_m=.002,
                                                         xyz=[0, 0, 0], origin=[0, 0, 0]))):
            with self.subTest(changes=changes):
                self.sample(**changes)
                report = self.check(1)
                self.assertEqual(report["invalid"], 1)
                self.assertIsNone(report["first_motion_p95_ms"])

    def test_reward_mean_requires_complete_consistent_trace(self):
        job = dict(environment_name="reach_duplo_vision", seed=7)
        self.schedule([job], suite="dm_control.manipulation")
        row = dict(steps=2, policy_s=1., full_s=2., segments=[dict(at_step=0, steps=2)],
                   first_command_ms=10., first_motion_ms=30., first_motion_m=.002,
                   rewards=[.25, .75], result=dict(mean_reward=.5, episode_return=1.,
                                                   peak_reward=.75, final_reward=.75))
        self.save(job, **row)
        report = self.check()
        self.assertNotIn("success_pct", report)
        self.assertEqual(report["mean_reward"], .5)
        row["rewards"][1] = 0.
        self.save(job, **row)
        self.assertIsNone(self.check(1)["mean_reward"])

    def test_tick_time_must_be_measured_on_the_commanded_arm(self):
        self.jobs = [dict(suite="robotwin", task="test", seed=0)]
        self.schedule(self.jobs)
        self.config.rename(self.folder / "schedule.json")
        event = dict(ms=20, arm="left", step=1, tick=2, prior_max_m=.0008, displacement_m=.002,
                     origin=[0, 0, 0], xyz=[.002, 0, 0])
        cmd = dict(arm="left", step=1, first_tick=1, last_tick=2)
        for key, value in (("tick", 2), ("tick", 1), ("arm", "right"), ("prior_max_m", .001)):
            self.sample(motion={**event, key: value}, tick_times_ms=[10, 20],
                        tick_count=2, tick_commands=[cmd])
            self.check(0 if key == "tick" and value == 2 else 1)

    def test_resume_refuses_unmanaged_output_changed_device_and_ambiguous_jobs(self):
        self.sample()
        self.rejected(*self.args)
        self.schedule(self.jobs)
        self.rejected(*self.args[:-1])
        self.schedule(self.jobs, device="2")
        self.rejected(*self.args)
        self.schedule(self.jobs[::-1])
        self.rejected(*self.args)
        self.schedule([self.jobs[0]] * len(self.jobs))
        self.rejected("--check-run", str(self.folder))
        self.schedule(self.jobs)
        (self.folder / "schedule.json").write_text(self.config.read_text())
        self.rejected(*self.args)

    def test_resume_refuses_stray_or_mismatched_record_without_rewriting(self):
        self.schedule(self.jobs)
        path = self.sample()
        stray = self.save(dict(task="unexpected"), error="old")
        self.assertEqual(self.check(1)["unexpected_files"], [stray.name])
        self.rejected(*self.args)
        path.write_text(stray.read_text())
        stray.unlink()
        before = path.read_bytes()
        self.rejected(*self.args)
        self.assertEqual(path.read_bytes(), before)

    def test_temporary_write_prevents_a_final_rate(self):
        self.schedule(self.jobs[:1])
        self.sample()
        (self.folder / "config.tmp").write_text("{")
        report = self.check(1)
        self.assertEqual(report["unexpected_files"], ["config.tmp"])
        self.assertIsNone(report["success_pct"])

    def test_resume_rejects_different_feedback_seed_and_unsupported_retry(self):
        tasks = ("CloseBlenderLid", "CloseDrawer", "PickPlaceCounterToSink")
        jobs = [dict(task=t, seed=7, split="target") for t in tasks]
        self.schedule(jobs, weights=str(Path.cwd()), suite="robocasa365")
        args = ["casa-feedback", *self.args[1:]]
        self.rejected(*args, "--seed", "8")
        error = self.save(jobs[0], error="reset failed")
        self.rejected(*args)
        self.assertTrue(error.is_file())

    def test_resume_archives_worker_errors_and_checks_after_exit(self):
        self.schedule(self.jobs)
        path = self.save(self.jobs[0], error="reset failed")
        before = path.read_bytes()
        with patch.object(cli.subprocess, "run") as worker, redirect_stdout(StringIO()):
            worker.return_value.returncode = 0
            self.assertEqual(cli.main(self.args), 1)
            worker.assert_called_once()
        self.assertEqual(next(self.folder.glob(f"prior-*/{path.name}")).read_bytes(), before)
        self.assertEqual(path.read_bytes(), before)

    def test_cpu_tail_resume_requires_the_recorded_device_and_exact_jobs(self):
        for name, jobs in (
            ("pro-rest", cli.roster(cli.BATCHES["pro-rest"])[-62:]),
            ("casa-target", [dict(task=t, split="target", seed=7)
                             for t in cli.kitchen_tasks("casa-target")[-4:]])
        ):
            args = [name, "--cpu-tail", *self.args[3:]]
            cfg = dict(weights=str(Path.cwd().resolve()), paced=True)
            if name == "pro-rest":
                cfg["mesa"] = True
            else:
                cfg["suite"] = "robocasa365"
            self.schedule(jobs, device="0", **cfg)
            self.rejected(*args)
            self.schedule(jobs[::-1], device="cpu", **cfg)
            self.rejected(*args)
            self.schedule(jobs, device="cpu", **cfg)
            with patch.object(cli.subprocess, "run") as worker, redirect_stdout(StringIO()), \
                    patch.dict(os.environ, {"MUJOCO_EGL_DEVICE_ID": "7"}):
                worker.return_value.returncode = 0
                self.assertEqual(cli.main(args), 1)
                self.assertEqual(worker.call_args.kwargs["env"]["AIRDIVE_DEVICE"], "cpu")
                self.assertEqual(worker.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
                self.assertNotIn("MUJOCO_EGL_DEVICE_ID", worker.call_args.kwargs["env"])
            report = self.check(1)
            self.assertEqual(report["device"], "cpu")
            self.assertEqual(report["missing"], len(jobs))
            self.assertIsNone(report["success_pct"])

    def test_another_launcher_cannot_use_the_same_output(self):
        import fcntl
        self.schedule(self.jobs)
        fd = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.rejected(*self.args)
        finally:
            os.close(fd)
