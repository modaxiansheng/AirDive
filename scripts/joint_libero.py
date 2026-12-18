"""Export one roster shard or run paced LIBERO with a local GPU ranker."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from scripts.base_schedule import HERE, PRO_STAGES, ROOT, environment, schedule, signature

STAGES = ("base200", "base1800", "pro800", "pro7200")


def roster(mode, stage, shard):
    if mode not in ("pose", "joint", "ready", "reuse") or stage not in STAGES or shard not in range(7):
        raise ValueError("invalid controller or shard")
    if mode == "pose" and stage in PRO_STAGES:
        raise ValueError("pose is a Base-only experiment")
    return schedule(stage in PRO_STAGES)[stage, shard]


def code_hash(mode):
    h = sha256(bytes.fromhex(signature("overlap")) + mode.encode())
    for p in [Path(__file__), HERE / "rank.sh", *sorted((ROOT / "airdive_joint").glob("*.py")),
              *sorted((ROOT / "airdive_fast").glob("*.py"))]:
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def write(path, obj):
    data = json.dumps(obj, allow_nan=False, default=lambda x: x.item())
    temp = path.with_suffix(".tmp")
    temp.write_text(data + "\n")
    temp.replace(path)


def run(args, data):
    env = environment(args.device)
    env["AIRDIVE_MODEL_PYTHON"] = str(args.python.absolute())
    os.environ.clear()
    os.environ.update(env)
    sys.path.insert(0, str(HERE / "sim"))
    from libero_compat import install
    install()
    import cv2
    from airdive_v2.planner import Planner
    from airdive_joint.runner import episode
    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    jobs = [json.loads(s) for s in data.splitlines()]
    (out / "jobs.jsonl").write_bytes(data)
    code = code_hash(args.mode)
    write(out / "config.json", dict(code=code, jobs=jobs, mode=args.mode,
                                     stage=args.stage, shard=args.shard, paced=True))
    start = perf_counter()
    worker = Planner(HERE / "rank.sh", args.weights.absolute())
    try:
        write(out / "startup.json", dict(seconds=perf_counter() - start, info=worker.info))
        for i, job in enumerate(jobs):
            key = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
            try:
                row = episode(job, worker, args.mode)
                row.update(mode=args.mode, code=code, online=True, cold=i == 0)
                write(out / (key + ".json"), row)
                print(key, row["result"]["success"], row["first_motion_ms"], flush=True)
            except Exception as exc:
                write(out / ("error-" + key + ".json"), dict(job=job, error=type(exc).__name__))
                raise
    finally:
        worker.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("pose", "joint", "ready", "reuse"), required=True)
    cli.add_argument("--stage", choices=STAGES, required=True)
    cli.add_argument("--shard", type=int, choices=range(7), required=True)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--device", help="One allocated CUDA device")
    cli.add_argument("--python", type=Path, help="Python in the model environment")
    cli.add_argument("--weights", type=Path, help="Local Qwen3.5-4B directory")
    cli.add_argument("--output", type=Path, help="Fresh directory for this shard")
    args = cli.parse_args()
    try:
        data = roster(args.mode, args.stage, args.shard)
    except ValueError as exc:
        cli.error(str(exc))
    if not args.run:
        sys.stdout.buffer.write(data)
        return
    if not __debug__ or sys.flags.optimize:
        cli.error("enable Python assertions")
    if (not args.device or "," in args.device or args.device in ("cpu", "-1")
            or not args.output or args.output.exists() or not args.weights or not args.python):
        cli.error("provide one --device, --python, --weights and a new --output")
    if (not args.python.is_file() or not os.access(args.python, os.X_OK)
            or args.weights.name.lower() != "qwen3.5-4b"
            or not (args.weights / "config.json").is_file()
            or not os.access(HERE / "rank.sh", os.X_OK)):
        cli.error("check the ranker executable, local checkpoint and rank.sh permissions")
    run(args, data)


if __name__ == "__main__":
    main()
