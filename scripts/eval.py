"""Launch one fixed AirDive evaluation in a local simulator environment."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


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
    "plus56": Batch("scripts.plus_local", 56, "stratified56", GGUF),
}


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


def launch(args):
    batch = BATCHES[args.name]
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
    if batch.module != TWIN:
        env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    if batch.roster:
        jobs = CONFIG / (batch.roster + ".jsonl")
        if not dry:
            if not jobs.is_file() and batch.module == TWIN:
                raise ValueError("Generate the three local rosters with python -m scripts.robotwin_roster")
            lines = [json.loads(s) for s in jobs.read_text().splitlines() if s.strip()]
            if len(lines) != batch.count or len({json.dumps(j, sort_keys=True) for j in lines}) != batch.count:
                raise ValueError(f"Expected {batch.count} distinct jobs in {jobs.name}")
        if batch.model != GGUF:
            cmd += ["--jobs", str(jobs)]
    if batch.model == GGUF:
        if args.model_python or args.device:
            raise ValueError("plus56 uses --llama-server on CPU. Omit --model-python and --device.")
        if not dry and not weights.is_file():
            raise ValueError("Provide a local GGUF file with --weights")
        env.update(AIRDIVE_LLAMA_SERVER=executable(args.llama_server, "llama-server", dry),
                   AIRDIVE_GGUF=model, AIRDIVE_PLUS_OUTPUT=output,
                   CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="2")
        return cmd, env

    if args.llama_server:
        raise ValueError("--llama-server applies only to plus56")
    if not dry and not weights.is_dir():
        raise ValueError("Provide a local checkpoint directory with --weights")
    worker = executable(args.model_python, "model-python", dry)
    device = args.device or os.getenv("AIRDIVE_DEVICE") or os.getenv("CUDA_VISIBLE_DEVICES")
    if not dry and (not device or "," in device or device == "-1"):
        raise ValueError("Select one GPU with --device or AIRDIVE_DEVICE")
    env["AIRDIVE_DEVICE"] = device or "<gpu>"
    cmd += ["--output", output, "--weights", model,
            "--python" if batch.model == RANKER else "--model-python", worker]
    if batch.model == RANKER:
        cmd += ["--retry-errors", "--paced"]
    elif batch.module == TWIN:
        root = os.getenv("ROBOTWIN_ROOT")
        if not dry and not (root and Path(root).is_dir()):
            raise ValueError("Set ROBOTWIN_ROOT to a local RoboTwin checkout")
        env["CUDA_VISIBLE_DEVICES"] = env["AIRDIVE_DEVICE"]
        cmd += ["--mode", "stream", "--max-plans", "2", "--frames", "--retry-errors"]
    elif batch.module == CASA or args.name == "casa-feedback":
        cmd += ["--split", "target", "--seed", str(args.seed or 7), "--max-plans", "1"]
        if batch.module == CASA:
            for task in kitchen_tasks(args.name):
                cmd += ["--task", task]
    return cmd, env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=BATCHES, nargs="?")
    parser.add_argument("--list", action="store_true", help="List batches, episode counts and models")
    parser.add_argument("--dry-run", action="store_true", help="Print the launch command without running it")
    parser.add_argument("--output", type=Path, help="Dedicated directory for this batch")
    parser.add_argument("--weights", type=Path, help="Local model directory or GGUF file for plus56")
    parser.add_argument("--model-python", help="Python executable for the model worker")
    parser.add_argument("--sim-python", default=sys.executable, help="Simulator Python (default current Python)")
    parser.add_argument("--llama-server", help="Local llama-server executable for plus56")
    parser.add_argument("--device", help="Single GPU selector (defaults to AIRDIVE_DEVICE or CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--seed", type=int, choices=(7, 8, 9), help="Seed for casa-feedback (default 7)")
    args = parser.parse_args(argv)
    if args.list:
        for name, batch in BATCHES.items():
            print(f"{name:16} {batch.count:3}  {batch.model}")
        return 0
    if not args.name:
        parser.error("Choose a batch or use --list")
    try:
        cmd, overrides = launch(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(shlex.join(["env", *(f"{k}={v}" for k, v in overrides.items()), *cmd]))
        return 0
    env = dict(os.environ, **overrides)
    paths = [str(ROOT)]
    if BATCHES[args.name].module == TWIN:
        paths.append(env["ROBOTWIN_ROOT"])
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(cmd, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
