"""Run new CPU-only LIBERO diagnostics with real simulation and optional Qwen."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from scripts.base_schedule import HERE, environment, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Root from scripts.prepare_libero")
    parser.add_argument("--output", type=Path, required=True, help="New directory for private diagnostics")
    parser.add_argument("--model-python", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--physics-only", action="store_true", help="Reset, render and execute one hold only")
    args = parser.parse_args()
    if args.physics_only == bool(args.model_python or args.weights) or (
            not args.physics_only and not (args.model_python and args.weights)):
        parser.error("Choose --physics-only or supply both --model-python and --weights")
    if not __debug__ or args.output.exists():
        parser.error("Use an unoptimized interpreter and a fresh output path")
    from scripts.prepare_libero import prepare
    prepare(args.assets, False, 4)
    root = args.assets.expanduser().resolve()
    from scripts.mesa_device import choose
    os.environ["AIRDIVE_MESA_DEVICE"] = choose()
    env = environment("")
    env.update(LIBERO_CONFIG_PATH=str(root / "config"), PYTHONPATH=str(HERE.parents[1]))
    vendor = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if vendor.is_file():
        env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(vendor))
    os.environ.clear()
    os.environ.update(env)
    sys.path[:0] = [str(HERE / "sim"), str(root / "LIBERO-PRO")]
    import libero_compat
    libero_compat.install()
    import cv2
    import numpy as np
    from airdive.api import Target
    from airdive.adapters.libero import Libero
    from scripts.model_check import check
    from scripts.cpu_transfer import CPUPlanner
    from airdive_joint.runner import policy, telemetry

    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.physics_only:
        context = nullcontext(None)
    else:
        from contextlib import closing
        check("ranker", args.weights, full=True)
        context = closing(CPUPlanner(args.model_python.absolute(), args.weights.absolute()))
    with context as worker:
        jobs = {name: json.loads(schedule(name == "pro")[stage, 0].splitlines()[0])
                for name, stage in (("base", "base200"), ("pro", "pro800"))}
        if worker is not None:
            # First historical ranked row in base-paired.csv. No outcome is read by the controller.
            jobs["dispatch"] = dict(suite="libero_10", task=1, episode=6, seed=2026, variant="base")
        for name, job in jobs.items():
            summary = dict(job=job, formal_credit=0, hardware="cpu", physics_only=args.physics_only)
            if worker is None:
                sim = Libero(**job)
                try:
                    obs = sim.reset()
                    if obs.camera.rgb.shape != (384, 384, 3) or not np.isfinite(obs.camera.depth).any():
                        raise ValueError("No usable RGB-D observation")
                    arm = obs.arms["right"]
                    sim.step(Target("right", arm.xyz, 1.))
                    if sim.steps != 1 or not np.isfinite(sim.proprio()["right"].xyz).all():
                        raise ValueError("Invalid simulator feedback")
                    summary.update(steps=sim.steps, rgb=list(obs.camera.rgb.shape))
                finally:
                    sim.close()
            else:
                record = dict(checkpoint={}, events=[])
                with policy("joint", record):
                    row = telemetry.measure(job, worker, True, registry="transfer",
                                            dispatch="overlap", variant="pose")
                if (not row.get("model_ran") or row["steps"] > row["budget"] or
                        len(row["trace"]["values"]) != row["steps"] or
                        type(row["result"]["success"]) is not bool):
                    raise ValueError("Missing live response or incomplete feedback")
                reply = row["model"] if row["model_used_for_dispatch"] else row["shadow_model"]
                if not reply["model_ms"] > 0 or set(reply["scores"]) != set("ABCD"):
                    raise ValueError("Missing ranker scores")
                summary.update(steps=row["steps"], native_success=row["result"]["success"],
                               model_ms=reply["model_ms"], rank_used=row["model_used_for_dispatch"])
                record.update(diagnostic=summary, execution=row, worker=worker.info)
                with (args.output / (name + "-trace.json")).open("x") as stream:
                    json.dump(record, stream, allow_nan=False, default=lambda value: value.item())
            (args.output / (name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
