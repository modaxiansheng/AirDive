"""Export or run a paced LIBERO shard or paired timing experiments."""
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
    if mode not in ("pose", "joint", "ready", "reuse", "reuse-ready") or stage not in STAGES or shard not in range(7):
        raise ValueError("invalid controller or shard")
    if mode == "pose" and stage in PRO_STAGES:
        raise ValueError("pose is a Base-only experiment")
    return schedule(stage in PRO_STAGES)[stage, shard]


def paired_roster(*, hold=False):
    """Five or fifteen resets per arm. Alternate the order while keeping each pair adjacent."""
    rows = []
    for episode in range(8, 13):
        for task in ((5,) if hold else (0, 3, 5)):
            job = dict(suite="libero_goal", variant="base", task=task, episode=episode, seed=2026)
            pair = len(rows) // 2
            for arm in ("BA" if pair % 2 else "AB"):
                rows.append(dict(pair=pair, arm=arm, job=job,
                                 mode="joint" if hold or arm == "A" else "reuse-ready"))
    return b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)


def verify_start(row, entry):
    """Return a comparable reset and confirm a fresh request for this instruction."""
    if row["job"] != entry["job"] or row["mode"] != entry["mode"] or row["budget"] != 300:
        raise RuntimeError("unexpected paired run")
    if row["requests"] != [sha256(row["instruction"].encode()).hexdigest()]:
        raise RuntimeError("missing request")
    keys = ("job", "budget", "instruction", "instruction_sha", "settled_state_sha", "vision_sha")
    return tuple(row[key] for key in keys) + (row["trace"]["origin_m"],)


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
    from airdive_joint.physical import read_result
    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    jobs = [json.loads(s) for s in data.splitlines()]
    (out / "jobs.jsonl").write_bytes(data)
    experiment = "hold" if args.hold_pairs else "paired" if args.paired else args.mode
    code = code_hash(experiment)
    write(out / "config.json", dict(code=code, jobs=jobs, mode=experiment,
                                     stage=args.stage, shard=args.shard, paced=True))
    start = perf_counter()
    worker = Planner(HERE / "rank.sh", args.weights.absolute())
    try:
        write(out / "startup.json", dict(seconds=perf_counter() - start, info=worker.info))
        for i, entry in enumerate(jobs):
            job = entry["job"] if args.paired else entry
            mode = entry["mode"] if args.paired else args.mode
            key = sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
            if args.paired:
                key = f"{entry['pair']:02d}-{i % 2}-{entry['arm']}-{key}"
            try:
                if args.hold_pairs:
                    from airdive_joint.hold_probe import episode as hold_episode
                    row = hold_episode(job, worker, enabled=entry["arm"] == "B")
                else:
                    row = episode(job, worker, mode, audit_request=args.paired)
                row.update(mode=mode, code=code, online=True, cold=i == 0)
                if args.paired:
                    row.update(pair=entry["pair"], arm=entry["arm"], ordinal=i % 2)
                if args.paired or mode == "reuse-ready":
                    raw = json.dumps(row, allow_nan=False, default=lambda x: x.item())
                    if read_result(raw, job)["status"] != "scored":
                        raise RuntimeError("unverified combined record")
                    if args.paired:
                        current = verify_start(json.loads(raw), entry)
                        if i % 2 == 0:
                            first = current
                        elif first != current:
                            write(out / ("unmatched-" + key + ".json"), row)
                            raise RuntimeError("different paired inputs")
                write(out / (key + ".json"), row)
                print(key, row["result"]["success"], row["first_motion_ms"], flush=True)
            except Exception as exc:
                write(out / ("error-" + key + ".json"), dict(job=job, error=type(exc).__name__))
                raise
    finally:
        worker.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--mode", choices=("pose", "joint", "ready", "reuse", "reuse-ready"))
    group.add_argument("--paired", action="store_true", help="Joint vs reuse-ready on 15 matched starts")
    group.add_argument("--hold-pairs", action="store_true", help="Goal 5 with and without a second readiness check")
    cli.add_argument("--stage", choices=STAGES)
    cli.add_argument("--shard", type=int, choices=range(7))
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--device", help="One allocated CUDA device")
    cli.add_argument("--python", type=Path, help="Python in the model environment")
    cli.add_argument("--weights", type=Path, help="Local Qwen3.5-4B directory")
    cli.add_argument("--output", type=Path, help="Fresh directory for this shard")
    args = cli.parse_args()
    args.paired = args.paired or args.hold_pairs
    try:
        if args.paired and (args.stage is not None or args.shard is not None):
            cli.error("paired experiments use their own fixed roster")
        if not args.paired and (args.stage is None or args.shard is None):
            cli.error("--mode requires --stage and --shard")
        data = paired_roster(hold=args.hold_pairs) if args.paired else roster(args.mode, args.stage, args.shard)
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
