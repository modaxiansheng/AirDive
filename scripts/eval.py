"""Launch one fixed AirDive evaluation in a local simulator environment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
from statistics import quantiles
import subprocess
import sys
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "smoke"
RANKER = "Qwen3.5-4B"
VISION = "Qwen2.5-VL-3B-Instruct"
GGUF = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
TWIN = "scripts.tick_twin"
CASA = "airdive_casa.evaluate"


@dataclass(frozen=True)
class Batch:
    module: str
    count: int
    roster: str = ""
    model: str = VISION


BATCHES = {
    "base40": Batch("scripts.steady_eval", 40, "base40", RANKER),
    "base-second": Batch("scripts.steady_eval", 40, "base_second", RANKER),
    "pro80": Batch("airdive_transfer.evaluate", 80, "transfer80", RANKER),
    "pro-rest": Batch("airdive_transfer.evaluate", 80, "pro_remainder", RANKER),
    "long10": Batch("scripts.extended_libero", 10, "long90", RANKER),
    "long-rest": Batch("scripts.extended_libero", 80, "long90_rest", RANKER),
    "table32": Batch(TWIN, 32, "table32"),
    "twin-a": Batch(TWIN, 34, "twin_a34"),
    "twin-b": Batch(TWIN, 34, "twin_b34"),
    "casa-transfer": Batch(CASA, 8),
    "casa-target": Batch(CASA, 46),
    "casa-feedback": Batch("scripts.kitchen_feedback", 3),
    "robosuite": Batch("scripts.native_suite", 6),
    "aloha": Batch("airdive_aloha.evaluate", 2),
    "dm-control": Batch("airdive_dm.evaluate", 3),
    "plus280": Batch("scripts.plus_local", 280, "plus280", GGUF),
    "plus56": Batch("scripts.plus_local", 56, "stratified56", GGUF),
}

CPU_TAILS = {
    "pro-rest": Batch("scripts.cpu_transfer", 62, "pro_remaining", RANKER),
    "casa-target": Batch("scripts.cpu_kitchen", 4),
}


def selected_batch(args):
    if not args.cpu_tail:
        return BATCHES[args.name]
    if args.name not in CPU_TAILS:
        raise ValueError("--cpu-tail applies only to pro-rest and casa-target")
    return CPU_TAILS[args.name]


def kitchen_tasks(name):
    transfer = (CONFIG / "kitchen_transfer.txt").read_text().split()
    groups = json.loads((CONFIG / "kitchen_target50.json").read_text())
    target = [task for group in groups.values() for task in group]
    remaining = [task for task in target if task not in transfer]
    if (len(target) != len(set(target)) or len(target) != 50 or len(transfer) != 8
            or len(set(transfer)) != 8 or len(remaining) != 46):
        raise ValueError("Expected 50 target tasks and eight transfer tasks with four overlaps")
    return transfer if name == "casa-transfer" else remaining


def executable(value, option, dry_run):
    if dry_run:
        return value or f"<{option}>"
    found = shutil.which(os.path.expanduser(value)) if value else None
    if not found:
        raise ValueError(f"Provide an executable with --{option}")
    # Resolving a virtual environment's Python symlink loses that environment.
    return str(Path(found).absolute())


def worker_environment(args, batch):
    if args.cpu_tail:
        if args.device is not None or args.egl_device is not None:
            raise ValueError("Omit GPU and EGL selectors for --cpu-tail")
        env = dict(AIRDIVE_DEVICE="cpu", CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1",
                   LP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        # Prefer the Mesa vendor on mixed GPU/CPU hosts. The simulator also
        # verifies that it found a unique software EGL device before rollout.
        vendor = os.getenv("__EGL_VENDOR_LIBRARY_FILENAMES")
        if not vendor:
            for root in os.getenv("XDG_DATA_DIRS", "/usr/local/share:/usr/share").split(os.pathsep):
                path = Path(root) / "glvnd/egl_vendor.d/50_mesa.json"
                if root and path.is_file():
                    vendor = str(path)
                    break
        if vendor:
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = vendor
        return env
    device = args.device if args.device is not None else (
        os.getenv("AIRDIVE_DEVICE") or os.getenv("CUDA_VISIBLE_DEVICES"))
    if not device or not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[a-zA-Z0-9/-]+", device):
        if not args.dry_run or args.device is not None:
            raise ValueError("Select one GPU with --device or AIRDIVE_DEVICE")
        device = "<gpu>"
    env = dict(AIRDIVE_DEVICE=device, CUDA_DEVICE_ORDER="PCI_BUS_ID", AIRDIVE_MODEL_GIB="10")
    if batch.module != TWIN:
        egl = args.egl_device if args.egl_device is not None else os.getenv("MUJOCO_EGL_DEVICE_ID")
        if egl is not None:
            if not re.fullmatch("[0-9]+", egl):
                raise ValueError("Expected a nonnegative EGL device index")
            env["MUJOCO_EGL_DEVICE_ID"] = egl
    return env


def launch(args):
    batch = selected_batch(args)
    dry = args.dry_run
    if args.seed is not None and args.name != "casa-feedback":
        raise ValueError("--seed applies only to casa-feedback")
    if not dry and not (args.weights and args.output):
        raise ValueError("Provide --weights and --output")
    weights = args.weights.expanduser().absolute() if args.weights else None
    output = str(args.output.expanduser().absolute()) if args.output else "<output>"
    model = str(weights) if weights else f"<{batch.model}>"
    sim = executable(args.sim_python, "sim-python", dry)
    cmd = [sim, "-u", "-m", batch.module]
    env = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    paths = [str(ROOT)]
    if batch.module == TWIN:
        root = os.getenv("ROBOTWIN_ROOT")
        if not dry and not (root and Path(root).is_dir()):
            raise ValueError("Set ROBOTWIN_ROOT to a local RoboTwin checkout")
        env["ROBOTWIN_ROOT"] = str(Path(root).absolute()) if root else "<ROBOTWIN_ROOT>"
        paths.append(env["ROBOTWIN_ROOT"])
    if os.getenv("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if batch.module != TWIN:
        env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    if args.egl_device is not None and (batch.module == TWIN or batch.model == GGUF):
        raise ValueError("--egl-device applies only to GPU MuJoCo batches")
    if batch.roster:
        jobs = CONFIG / (batch.roster + ".jsonl")
        if not dry or args.cpu_tail:
            if not jobs.is_file() and batch.module == TWIN:
                raise ValueError("Generate the three local rosters with python -m scripts.robotwin_roster")
            roster(batch)
        if batch.model != GGUF:
            cmd += ["--jobs", str(jobs)]
    if batch.model == GGUF:
        if args.model_python or args.device is not None:
            raise ValueError("LIBERO-Plus uses --llama-server on CPU. Omit --model-python and --device.")
        if not dry and not weights.is_file():
            raise ValueError("Provide a local GGUF file with --weights")
        env.update(AIRDIVE_LLAMA_SERVER=executable(args.llama_server, "llama-server", dry),
                   AIRDIVE_GGUF=model, AIRDIVE_PLUS_OUTPUT=output, AIRDIVE_PLUS_ROSTER=batch.roster,
                   CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="2")
        return cmd, env

    if args.llama_server:
        raise ValueError("--llama-server applies only to LIBERO-Plus")
    if not dry and not weights.is_dir():
        raise ValueError("Provide a local checkpoint directory with --weights")
    worker = executable(args.model_python, "model-python", dry)
    env.update(worker_environment(args, batch))
    cmd += ["--output", output, "--weights", model,
            "--python" if batch.model == RANKER else "--model-python", worker]
    if batch.model == RANKER:
        cmd += ["--retry-errors", "--paced"]
        if args.cpu_tail:
            cmd.append("--mesa")
    elif batch.module == TWIN:
        env["CUDA_VISIBLE_DEVICES"] = env["AIRDIVE_DEVICE"]
        cmd += ["--mode", "stream", "--max-plans", "2", "--frames", "--retry-errors"]
    elif args.name.startswith("casa-"):
        cmd += ["--split", "target", "--seed", str(args.seed or 7), "--max-plans", "1"]
        if args.name != "casa-feedback":
            for task in kitchen_tasks(args.name)[-batch.count:]:
                cmd += ["--task", task]
    return cmd, env


def trial_id(job):
    # Match airdive.run.digest without importing the simulator stack.
    if not isinstance(job, dict) or not job:
        raise ValueError("Expected a nonempty job object")
    return sha256(json.dumps(job, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def roster(batch):
    path = CONFIG / (batch.roster + ".jsonl")
    jobs = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if len(jobs) != batch.count or len(set(map(trial_id, jobs))) != batch.count:
        raise ValueError(f"Expected {batch.count} distinct jobs in {path.name}")
    if batch == CPU_TAILS["pro-rest"] and jobs != roster(BATCHES["pro-rest"])[-batch.count:]:
        raise ValueError("The CPU task list differs from the final 62 pro-rest jobs")
    return jobs


def manifest(folder):
    files = [folder / f for f in ("config.json", "schedule.json") if (folder / f).is_file()]
    if len(files) != 1:
        raise ValueError("Expected exactly one config.json or schedule.json in the run directory")
    cfg = json.loads(files[0].read_text())
    if not isinstance(cfg, dict) or not isinstance(cfg.get("jobs"), list) or not cfg["jobs"]:
        raise ValueError("Missing or empty job list")
    if len(set(map(trial_id, cfg["jobs"]))) != len(cfg["jobs"]):
        raise ValueError("Duplicate jobs in the run directory")
    if not isinstance(cfg.get("device"), str) or not cfg["device"].strip() or "," in cfg["device"]:
        raise ValueError("Expected one recorded run device")
    return cfg


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
            "Expected a finite nonnegative measurement")
    return value


def count(value):
    require(type(value) is int and value >= 0, "Invalid step count")
    return value


def check_trajectory(row, continuous, suite):
    steps = count(row["steps"])
    elapsed = number(row["policy_s"] if "policy_s" in row else row["seconds"])
    full = number(row["full_s"] if "full_s" in row else row["end_to_end_s"])
    require(0 < elapsed <= full, "Inconsistent episode duration")
    if not continuous:
        require(steps <= count(row["budget"]), "Step budget exceeded")
    moves = row["segments" if continuous else "moves"]
    require(isinstance(moves, list), "Missing trajectory")
    end = active = 0
    stop = 0.
    for move in moves:
        start, length = count(move["at_step"]), count(move["steps"])
        require(start >= end and length > 0, "Overlapping or empty action segment")
        end = start + length
        active += length
        if not continuous:
            require(stop <= number(move["start_ms"]) <= number(move["end_ms"]) <= elapsed * 1000,
                    "Action segment outside episode")
            stop = move["end_ms"]
    require(end <= steps and active + count(row.get("holds", 0)) == steps,
            "Incomplete trajectory coverage")
    if suite == "robosuite":
        require(isinstance(row["actions"], list) and len(row["actions"]) == steps, "Missing action samples")
    if suite == "robotwin":
        times = row["tick_times_ms"]
        require(isinstance(times, list) and isinstance(row["tick_commands"], list) and
                len(times) == count(row["tick_count"]) and len(row["tick_commands"]) == steps,
                "Missing physics samples")
        last = -1
        for t in times:
            require(last < number(t) <= elapsed * 1000, "Invalid physics clock")
            last = t
        last = 0
        for index, cmd in enumerate(row["tick_commands"], 1):
            require(count(cmd["step"]) == index and count(cmd["first_tick"]) == last + 1
                    <= count(cmd["last_tick"]) <= len(times), "Broken command tick range")
            last = cmd["last_tick"]
        require(last == len(times), "Unassigned physics samples")
    command = row["first_command_ms"] if "first_command_ms" in row else row["first_move_ms"]
    if moves:
        require(number(command) <= elapsed * 1000, "Command outside episode")
        if not continuous:
            sample = row["actions"][0] if suite == "robosuite" else moves[0]
            require(command == sample["start_ms"], "First command timestamp mismatch")
    else:
        require(command is None, "Command without a trajectory")
    ms = row["first_motion_ms"]
    if ms is None:
        require(row.get("motion") is None and row.get("first_motion_m") is None and
                row.get("command_motion_ms") is None, "Unreported physical motion")
        return
    require(command is not None and command <= number(ms) <= elapsed * 1000 and
            (continuous or any(m["start_ms"] <= ms <= m["end_ms"] for m in moves)),
            "Motion outside commanded interval")
    if suite in ("robocasa365", "robosuite") or continuous or "first_motion_m" in row:
        require(number(row["first_motion_m"]) >= .001, "Motion below 1 mm")
    if suite in ("robosuite", "gym_aloha", "robotwin") or "motion" in row:
        event = row["motion"]
        step = count(event["step"])
        require(1 <= step <= steps and number(event["ms"]) == ms, "Motion event mismatch")
        distance = number(event["displacement_m"])
        require(distance >= .001 and distance == row.get("first_motion_m", distance) and
                len(event["origin"]) == len(event["xyz"]) == 3 and
                math.isclose(math.dist(event["origin"], event["xyz"]), distance),
                "Invalid motion displacement")
        if suite == "robotwin":
            tick = count(event["tick"])
            cmd = row["tick_commands"][step-1]
            require(1 <= tick <= len(times) and times[tick-1] == ms and
                    cmd["first_tick"] <= tick <= cmd["last_tick"] and cmd["arm"] == event["arm"]
                    and number(event["prior_max_m"]) < .001, "Motion disagrees with physics tick")
    return ms


def outcome(row, continuous):
    result = row["result"]
    if not continuous:
        require(type(result["success"]) is bool, "Missing native boolean success")
        return result["success"]
    rewards = row["rewards"]
    require("success" not in result and isinstance(rewards, list) and len(rewards) == row["steps"]
            and rewards and all(number(r) <= 1 for r in rewards), "Invalid continuous reward trace")
    for name, expected in (("episode_return", sum(rewards)), ("mean_reward", sum(rewards)/len(rewards)),
                           ("peak_reward", max(rewards)), ("final_reward", rewards[-1])):
        require(math.isclose(number(result[name]), expected, abs_tol=1e-12), "Reward mismatch")
    return result["mean_reward"]


def check_run(folder, cfg=None):
    """Audit one device and one schedule. Skip metadata and archived error attempts."""
    cfg = cfg or manifest(folder)
    jobs = {trial_id(job): job for job in cfg["jobs"]}
    metadata = r"config|schedule|startup|start-[0-9]+|error-[0-9a-f]{16}-[0-9]+"
    extra = sorted(p.name for p in folder.iterdir() if p.suffix == ".tmp" or
                   (p.suffix == ".json" and p.stem not in jobs and not re.fullmatch(metadata, p.stem)))
    continuous = cfg.get("suite") == "dm_control.manipulation"
    missing, errors, invalid, outcomes, motion = [], [], {}, [], []
    for uid, job in jobs.items():
        path = folder / (uid + ".json")
        if not path.exists():
            missing.append(uid)
            continue
        try:
            row = json.loads(path.read_text())
            require(trial_id(row["job"]) == uid and row["job"] == job, "Job identity mismatch")
            if "error" in row:
                require("result" not in row and isinstance(row["error"], str) and row["error"].strip(),
                        "Ambiguous error record")
                errors.append(uid)
                continue
            ms = check_trajectory(row, continuous, cfg.get("suite", job.get("suite")))
            outcomes.append(outcome(row, continuous))
            if ms is not None:
                motion.append(ms)
        except (KeyError, IndexError, ValueError, TypeError, OverflowError, OSError) as exc:
            invalid[uid] = str(exc)
    complete = len(outcomes) == len(jobs) and not extra
    report = dict(device=cfg["device"], scheduled=len(jobs), completed=len(outcomes),
                  missing=len(missing), errors=len(errors), invalid=len(invalid), complete=complete,
                  with_motion=len(motion), no_motion=len(outcomes)-len(motion),
                  first_motion_p95_ms=None, missing_ids=missing, error_ids=errors,
                  invalid_records=invalid, unexpected_files=extra)
    if motion:
        p95 = quantiles(motion, n=100, method="inclusive")[94] if len(motion) > 1 else motion[0]
        report["first_motion_p95_ms"] = round(p95, 4)
    if continuous:
        report["mean_reward"] = sum(outcomes)/len(jobs) if complete else None
    else:
        report["successes"] = sum(outcomes)
        report["success_pct"] = round(100*sum(outcomes)/len(jobs), 3) if complete else None
    return report


def print_check(folder):
    report = check_run(folder)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["complete"] else 1


def prepare_resume(folder, args, env):
    cfg = manifest(folder)
    batch = selected_batch(args)
    scheduled = batch.module == TWIN or args.name == "aloha"
    require((folder / "schedule.json").exists() == scheduled, "Incompatible manifest type")
    device = "cpu" if batch.model == GGUF else env["AIRDIVE_DEVICE"]
    require(cfg["device"] == device, "Changed device requires a separate output directory")
    require(len(cfg["jobs"]) == batch.count, "Different batch size")
    if batch.roster:
        require(cfg["jobs"] == roster(batch), "Job list changed")
    elif args.name.startswith("casa-"):
        tasks = (("CloseBlenderLid", "CloseDrawer", "PickPlaceCounterToSink")
                 if args.name == "casa-feedback" else kitchen_tasks(args.name)[-batch.count:])
        expected = [dict(task=t, split="target", seed=args.seed or 7) for t in tasks]
        require(cfg["jobs"] == expected, "Kitchen tasks or seed changed")
    if batch.model != GGUF:
        weights = args.weights.expanduser().absolute()
        previous = cfg.get("model") if batch.model == RANKER else cfg.get("weights")
        require(previous == str(weights if batch.model == RANKER else weights.resolve()),
                "Changed model path requires a separate output directory")
    report = check_run(folder, cfg)
    require(not report["invalid"] and not report["unexpected_files"],
            "Unsafe existing records. Inspect the directory with --check-run")
    if report["complete"]:
        return
    if batch.module == TWIN:
        # The simulator schedule hashes the adapter, while these scripts are
        # fingerprinted in the individual traces.
        scripts = dict(tick_sha="tick_twin", measurement_sha="motion_eval",
                       base_controller_sha="twin_eval", controller_sha="twin_table")
        hashes = {key: sha256((ROOT / "scripts" / (name + ".py")).read_bytes()).hexdigest()
                  for key, name in scripts.items()}
        for job in cfg["jobs"]:
            uid = trial_id(job)
            if uid not in report["missing_ids"] and uid not in report["error_ids"]:
                row = json.loads((folder / (uid + ".json")).read_text())
                require(all(row.get(k) == v for k, v in hashes.items()), "RoboTwin code changed")
    if report["errors"]:
        require(batch.model in (RANKER, GGUF) or batch.module == TWIN or args.name == "robosuite",
                "This evaluator skips existing errors. Use a fresh output directory")
    # The worker checks its own code fingerprint and full schedule before writing.
    # Archive files that it may replace on retry, including overwritten startup logs.
    paths = [folder / f"{uid}.json" for uid in report["error_ids"]]
    paths.extend(folder.glob("startup.json"))
    for uid in report["error_ids"] + report["missing_ids"]:
        paths.extend(folder.glob(f"{uid}-*.png"))
    if paths:
        archive = Path(mkdtemp(prefix="prior-", dir=folder))
        for path in paths:
            shutil.copy2(path, archive / path.name)


@contextmanager
def output_lock(args, env):
    import fcntl

    folder = args.output.expanduser().absolute()
    if not args.resume:
        folder.mkdir(exist_ok=True, parents=True)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another launcher is writing to this directory") from None
        if args.resume:
            require(not any(p.is_symlink() or p.suffix == ".tmp" for p in folder.iterdir()),
                    "Inspect links or unfinished writes before resuming")
            prepare_resume(folder, args, env)
        elif any(folder.iterdir()):
            raise ValueError("Use an empty directory or --resume for a matching run")
        yield folder, fd
    finally:
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=BATCHES, nargs="?")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list", action="store_true", help="List batches, episode counts and models")
    modes.add_argument("--dry-run", action="store_true", help="Print the worker command without running it")
    modes.add_argument("--check-run", type=Path, help="Check one run offline and print JSON")
    parser.add_argument("--cpu-tail", action="store_true",
                        help="Use CPU for the final 62 pro-rest or 4 casa-target jobs")
    parser.add_argument("--resume", action="store_true", help="Resume a matching run in --output")
    parser.add_argument("--output", type=Path, help="Dedicated directory for this batch")
    parser.add_argument("--weights", type=Path, help="Local model directory or GGUF file for LIBERO-Plus")
    parser.add_argument("--model-python", help="Python executable for the model worker")
    parser.add_argument("--sim-python", default=sys.executable, help="Simulator Python (default current Python)")
    parser.add_argument("--llama-server", help="Local llama-server executable for LIBERO-Plus")
    parser.add_argument("--device", help="Single GPU selector (defaults to AIRDIVE_DEVICE or CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--egl-device", help="MuJoCo EGL index (defaults to MUJOCO_EGL_DEVICE_ID)")
    parser.add_argument("--seed", type=int, choices=(7, 8, 9), help="Seed for casa-feedback (default 7)")
    args = parser.parse_args(argv)
    if args.check_run or args.list:
        allowed = {"list", "cpu_tail"} if args.list else {"check_run"}
        if any(value != parser.get_default(key) for key, value in vars(args).items()
               if key not in allowed):
            parser.error("Run --check-run and --list without launch arguments")
    if args.list:
        for name, batch in (CPU_TAILS if args.cpu_tail else BATCHES).items():
            print(f"{name:16} {batch.count:3}  {batch.model}")
        return 0
    try:
        if args.check_run:
            return print_check(args.check_run.expanduser())
        if not args.name:
            parser.error("Choose a batch or use --list")
        cmd, overrides = launch(args)
        # Let the CPU renderer select its validated Mesa device even if the
        # parent shell still selects an EGL index from a previous GPU run.
        unset = ["MUJOCO_EGL_DEVICE_ID"] if args.cpu_tail else []
        if args.dry_run:
            options = [arg for key in unset for arg in ("-u", key)]
            print(shlex.join(["env", *options, *(f"{k}={v}" for k, v in overrides.items()), *cmd]))
            return 0
        env = dict(os.environ, **overrides)
        for key in unset:
            env.pop(key, None)
        with output_lock(args, env) as (folder, fd):
            status = subprocess.run(cmd, env=env, pass_fds=(fd,)).returncode
            return status or print_check(folder)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
