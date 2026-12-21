"""Check a trusted AirDive checkout and local dependencies without starting an episode."""
import argparse
from contextlib import redirect_stdout
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys


def require(value, description):
    if not value:
        raise ValueError(description)


def files(paths):
    missing = [str(p) for p in paths if not p.is_file() or not p.stat().st_size
               or not os.access(p, os.R_OK)]
    require(not missing, f"{len(missing)} missing/empty/unreadable files, first five {missing[:5]}")


def envdir(key):
    value = os.getenv(key)
    require(value and Path(value).is_absolute() and Path(value).is_dir(),
            f"Set {key} to an absolute directory on this machine")
    return Path(value)


def core():
    import cv2, numpy, PIL, scipy, yaml
    for module, minimum in ((cv2, (4, 6)), (numpy, (1, 24)), (PIL, (9, 1)),
                            (scipy, (1, 10)), (yaml, (6,))):
        parts = tuple(map(int, re.findall(r"\d+", module.__version__)))[:len(minimum)]
        require(parts >= minimum, f"Upgrade {module.__name__} to {minimum} or newer")
    return dict(python=platform.python_version(),
                **{m.__name__: m.__version__ for m in (cv2, numpy, PIL, scipy, yaml)})


def model_probe(kind, weights):
    import torch, transformers, safetensors
    from transformers import Qwen3_5ForConditionalGeneration
    report = core()
    require(tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 7), "Use Torch >=2.7")
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "Expose exactly one BF16 CUDA device to the worker")
    if kind == "dojo":
        import math
        import torchvision
        limit = float(os.getenv("AIRDIVE_MODEL_GIB", "10"))
        require(math.isfinite(limit) and limit > 0, "Invalid AIRDIVE_MODEL_GIB")
        from transformers import AutoProcessor
        from scripts import dojo_vlm
        AutoProcessor.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
        report["torchvision"] = torchvision.__version__
    else:
        from airdive_v2.planner import SKILLS
        from transformers import AutoTokenizer
        require(torch.cuda.get_device_properties(0).total_memory >= 11 * 2**30,
                "Planner requires at least 11 GiB device capacity")
        tok = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
        require(all(len(tok.encode(k, add_special_tokens=False)) == 1 for k in SKILLS),
                "Expected one token per skill")
    print(json.dumps(dict(report, torch=torch.__version__, transformers=transformers.__version__,
                          safetensors=safetensors.__version__, gpu=torch.cuda.get_device_name(0))))


def worker(a, env):
    binary = a.model_python
    require(binary and binary.is_file() and os.access(binary, os.X_OK), "Set --model-python")
    require(a.weights and a.weights.is_dir(), "Set --weights")
    env = dict(env, AIRDIVE_MODEL_PYTHON=str(binary.absolute()), PYTHONPATH=str(a.repo))
    launcher = binary.absolute()
    if a.suite != "dojo":
        launcher = a.repo / "experiments/base/rank.sh"
        env["CUDA_VISIBLE_DEVICES"] = a.device
    elif "AIRDIVE_DEVICE" in env:
        env["CUDA_VISIBLE_DEVICES"] = env["AIRDIVE_DEVICE"]
    p = subprocess.run([str(launcher), "-B", str(Path(__file__).resolve()), "_worker",
                        a.suite, str(a.weights.absolute())], env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=120)
    require(p.returncode == 0, "Model probe failed: " + (p.stderr.strip().splitlines() or ["no stderr"])[-1])
    return json.loads(p.stdout.splitlines()[-1])


def libero(a, schedule):
    from scripts.base_schedule import HERE
    import yaml
    config = envdir("LIBERO_CONFIG_PATH") / "config.yaml"
    files([config])
    cfg = yaml.safe_load(config.read_text())
    require(os.access(config.parent, os.W_OK), "LIBERO_CONFIG_PATH is not writable")
    for k in ("bddl_files", "init_states", "assets", "benchmark_root"):
        path = Path(cfg[k])
        require(path.is_absolute() and path.is_dir(), f"Update {k} in {config}")
    require(any(Path(cfg["assets"]).iterdir()), "Empty LIBERO assets directory")
    sys.path.insert(0, str(HERE / "sim"))
    import libero_compat
    libero_compat.install()
    import libero.libero as package
    from airdive.adapters.libero import _benchmark, _task
    from airdive_joint.runner import episode
    from airdive_joint.physical import read_result
    import mujoco
    checkout = Path(package.__file__).resolve().parent
    require(checkout == Path(cfg["benchmark_root"]).resolve(),
            f"Loaded {checkout} but configured {cfg['benchmark_root']}")
    pairs = {(r["suite"], r["task"]) for data in schedule.values()
             for r in map(json.loads, data.splitlines())}
    needed = []
    for name, index in sorted(pairs):
        base = name.rsplit("_", 1)[0] if a.suite == "pro" else name
        bench, _ = _benchmark(a.suite, base)
        item = bench.get_task(index)
        bddl = (Path(package.get_libero_path("bddl_files")) / name / item.bddl_file
                if a.suite == "pro" else Path(bench.get_task_bddl_file_path(index)))
        needed += [bddl, Path(package.get_libero_path("init_states")) / name / item.init_states_file]
    files(needed)
    if a.trusted_states:
        for name, index in sorted(pairs):
            base = name.rsplit("_", 1)[0] if a.suite == "pro" else name
            _, _, states, _ = _task(a.suite, name, base, index)
            require(len(states) >= 50, f"Missing states in {name} task {index}")
    context = mujoco.GLContext(384, 384)
    try:
        context.make_current()
        from OpenGL import GL
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        require("llvmpipe" in renderer.lower(), f"Expected Mesa llvmpipe, got {renderer}")
    finally:
        context.free()
    return dict(tasks=len(pairs), states_loaded=a.trusted_states,
                renderer=renderer, package=str(checkout),
                versions={k: version(k) for k in ("torch", "robosuite", "mujoco", "PyOpenGL")})


def dojo():
    root = envdir("ROBODOJO_ROOT")
    import yaml
    from scripts.dojo_shards import inventory, DEFAULT_SEEDS
    from scripts import dojo_eval
    required = [root / x for x in ("src/eval_client/eval_env.py", "Assets/Robots/x5/curobo.yml",
                                    "scripts/internal/task_inventory.py", "env_cfg/arx_x5.yml",
                                    "task/RoboDojo/config/_task.yml")]
    files(required)
    cfg = yaml.safe_load((root / "env_cfg/arx_x5.yml").read_text())
    rows, limits = inventory(root, (), DEFAULT_SEEDS, None)
    require(len(rows) == 6300 and "general_pickup" in limits, "Unexpected official roster")
    needed = [root / "env_cfg" / k / (cfg["config"][k] + ".yml")
              for k in ("sim", "camera", "scene", "robot")]
    for task in limits:
        needed.extend([root / "task/RoboDojo/config" / (task + ".yml"),
                       root / "task/RoboDojo/tasks" / (task + ".py")])
    layouts = [root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(r["seed"]) /
               f"{r['task']}_{r['episode']}.json" for r in rows]
    files(needed + layouts)
    for layout in layouts:
        try:
            json.loads(layout.read_bytes())
        except ValueError as exc:
            raise ValueError(f"Malformed layout {layout}") from exc
    return dict(layouts=len(rows), tasks=len(limits))


def kit():
    mirror = envdir("AIRDIVE_OFFLINE_ASSETS") / "Materials/2023_1/Base"
    require(mirror.is_dir() and any(mirror.iterdir()), f"Missing materials in {mirror}")
    if os.getenv("AIRDIVE_KIT_EXPERIENCE"):
        files([Path(os.environ["AIRDIVE_KIT_EXPERIENCE"])])
    require((envdir("ROBODOJO_ROOT") / "XPolicyLab").is_dir(), "Missing XPolicyLab")
    root = envdir("ROBODOJO_ROOT")
    for folder in (root, root / "XPolicyLab"):
        require(str(folder) in sys.path, f"Add {folder} to PYTHONPATH")
    for module in ("isaaclab", "curobo", "omegaconf"):
        require(importlib.util.find_spec(module), "Missing " + module)
    import torch
    require(torch.cuda.device_count() == 1, "Expose one GPU in the Isaac environment")
    return dict(isaacsim=version("isaacsim"), torch=torch.__version__)


def compare_versions(report):
    warnings = []
    expected = {
        "core": {"python": "3.10.22", "numpy": "1.26.4", "scipy": "1.15.3", "cv2": "4.11.0"},
        "simulator": {"torch": "2.13.0", "robosuite": "1.4.0", "mujoco": "3.2.3", "PyOpenGL": "3.1.10"},
        "worker": {"torch": "2.13.0+cu130", "transformers": "5.10.4"},
    }
    if report["suite"] == "dojo":
        expected = {"worker": expected["worker"]}
        if "kit" in report and not report["kit"]["isaacsim"].startswith("6.1"):
            warnings.append("Development simulator used adapted Isaac Sim 6.1")
    for group, versions in expected.items():
        actual = (report.get("libero", {}).get("versions", {}) if group == "simulator"
                  else report.get(group, {}))
        for key, ref in versions.items():
            if key in actual and actual[key] != ref:
                warnings.append(f"{group}.{key} installed {actual[key]}, recorded {ref}")
    return warnings


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=("base", "pro", "dojo"))
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--dry-run", action="store_true", help="Check repository and local schedules only")
    cli.add_argument("--trusted-states", action="store_true",
                     help="LIBERO only. Deserialize all trusted initial states (pickle can execute code)")
    cli.add_argument("--model-python", type=Path, default=os.getenv("MODEL_PYTHON") or None)
    cli.add_argument("--weights", type=Path, default=os.getenv("QWEN_DIR") or None)
    cli.add_argument("--device", default="0", help="LIBERO worker GPU, see --device in joint_libero")
    a = cli.parse_args()
    if a.model_python:
        a.model_python = a.model_python.expanduser().absolute()
    if a.weights:
        a.weights = a.weights.expanduser().absolute()
    if a.trusted_states and (a.dry_run or a.suite == "dojo"):
        cli.error("--trusted-states is only valid for a live Base or PRO preflight")
    a.repo = a.repo.resolve()
    os.chdir(a.repo)
    sys.path.insert(0, str(a.repo))
    is_dojo = a.suite == "dojo"
    report = dict(suite=a.suite, episodes_run=0, dry_run=a.dry_run)
    errors = {}
    def attempt(name, fun):
        try:
            with redirect_stdout(sys.stderr):
                report[name] = fun()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    def sources():
        paths = (["scripts/dojo_eval.py", "scripts/dojo_vlm.py", "scripts/robodojo_jobs.py",
                  "scripts/dojo_shards.py", "scripts/motion_eval.py", "airdive/qwen.py",
                  "airdive/run.py", "airdive/adapters/robodojo.py"] if is_dojo else
                 ["scripts/joint_libero.py", "experiments/base/sim/libero_compat.py",
                  "airdive/adapters/libero.py", "airdive_transfer/evaluate.py",
                  "airdive_v3/evaluate.py", "scripts/libero_overlap.py",
                  "airdive_joint/runner.py", "airdive_v2/planner.py", "experiments/base/rank.sh"])
        files(map(Path, paths + ["scripts/model_check.py", "scripts/models.json"]))
        for path in map(Path, paths):
            if path.suffix == ".py":
                compile(path.read_bytes(), str(path), "exec")
        require(json.loads(Path("scripts/models.json").read_text())["ranker"]["files"],
                "Missing model manifest")
        if not is_dojo:
            require(os.access("experiments/base/rank.sh", os.X_OK), "chmod +x experiments/base/rank.sh")
            require(__debug__ and a.device and a.device not in ("cpu", "-1") and "," not in a.device,
                    "Enable assertions and specify one GPU")
        return paths
    attempt("sources", sources)
    schedule = {}
    if not is_dojo:
        def stages():
            from scripts.base_schedule import schedule as build
            schedule.update(build(a.suite == "pro"))
            return {k: sum(len(batch.splitlines()) for (stage, _), batch in schedule.items()
                           if stage == k) for k in sorted({s for s, _ in schedule})}
        attempt("schedule", stages)
    if not a.dry_run:
        if not is_dojo and schedule:
            from scripts.base_schedule import environment
            env = environment(a.device)
            os.environ.clear()
            os.environ.update(env)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        def checkpoint():
            from scripts.model_check import check
            require(a.weights and (is_dojo or a.weights.name.lower() == "qwen3.5-4b"),
                    "Set --weights to the Qwen3.5-4B directory")
            return check("dojo" if is_dojo else "ranker", a.weights, full=True)
        attempt("checkpoint", checkpoint)
        attempt("core", core)
        if is_dojo:
            attempt("inventory", dojo)
            attempt("kit", kit)
        elif schedule:
            attempt("libero", lambda: libero(a, schedule))
        if "checkpoint" not in errors:
            attempt("worker", lambda: worker(a, os.environ))
        else:
            errors["worker"] = "Skipped until checkpoint verification succeeds"
    report.update(errors=errors, version_drift=compare_versions(report),
                  status="blocked" if errors else "plan_only" if a.dry_run else "checks_passed")
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        model_probe(*sys.argv[2:])
    else:
        sys.exit(main())
