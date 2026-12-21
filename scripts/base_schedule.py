"""Rebuild the published 7-way LIBERO Base and PRO schedules without simulator imports."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from scripts.base_report import ROOT, SUITES, SHA256, check, matched, read

HERE = ROOT / "experiments" / "base"
SCHEDULE_SHA = "201f1184e82f848f5bd10410b6776a13aa8e6cdfbd7e431c7672114af209ba46"
RECORDED_CODE_SHA = {
    "overlap": "8186a0918b88768c644ab77f2b32806bfa19079b4699ecf38affa0d3dcb1deba",
    "wait": "3a8ac22ec8d36691ff50f4a1268646cc3348477ef2b083e3def0d4c099dfbdc6",
}
CODE_SHA = {
    "overlap": "d8d760ffd2f6c8d7fbb60aa6e099b776459b2285be105245cdbe24cef91f703a",
    "wait": "927e51fd3a44d078453a675ecd151c9c8bcdd2da26ed0d5f2522377aeabbbe2d",
}
STAGES = {"base200": ("base200", "overlap"), "wait200": ("base200", "wait"),
          "base1800": ("base1800", "overlap")}


PRO_STAGES = {"pro800": ("pro800", "overlap"), "pro7200": ("pro7200", "overlap")}
PRO_SHA = "f85b7bacfe98d4ee0a0ffa14d6067f725077def3bfd1e125931edc318cf64099"


def schedule(pro=False):
    pilot = range(8, 13)
    stages = {"base200": pilot, "base1800": [e for e in range(50) if e not in pilot]}
    names = SUITES
    if pro:
        stages = dict(zip(PRO_STAGES, stages.values()))
        names = [s + "_" + a for s in SUITES for a in ("object", "swap", "task", "lan")]
    manifests = {}
    for name, states in stages.items():
        workers = [[] for _ in range(7)]
        for k, episode in enumerate(states):
            rows = [dict(suite=s, variant="pro" if pro else "base", task=t, episode=episode, seed=2026)
                    for s in names for t in range(10)]
            random.Random(20261218 + episode).shuffle(rows)
            for i, row in enumerate(rows):
                workers[(k * len(rows) + i) % 7].append(row)
        for i, batch in enumerate(workers):
            manifests[name, i] = "".join(json.dumps(j, separators=(",", ":")) + "\n"
                                         for j in batch).encode()
    check(sha256(b"".join(manifests.values())).hexdigest() == (PRO_SHA if pro else SCHEDULE_SHA),
          "Roster bytes differ from the original manifests")
    return manifests


def signature(mode):
    """Mirror the simulator fingerprint in a standard-library-only process."""
    h = sha256()
    for package in ("airdive", "airdive_v2", "airdive_v3"):
        for path in sorted((ROOT / package).rglob("*.py")):
            h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    path = ROOT / "scripts/native_eval.py"
    h = sha256(h.digest() + b"scripts/native_eval.py\0" + path.read_bytes())
    h = sha256(h.digest())
    for path in sorted((ROOT / "airdive_transfer").glob("*.py")):
        h.update(b"airdive_transfer/" + path.name.encode() + b"\0" + path.read_bytes())
    h = sha256(h.digest())
    h.update(b"transfer\0" + mode.encode() + b"\0")
    for name in ("cpu_transfer.py", "libero_overlap.py"):
        h.update(name.encode() + b"\0" + (ROOT / "scripts" / name).read_bytes())
    return sha256(h.digest() + (HERE / "runner.py").read_bytes() +
                  (HERE / "sim/libero_compat.py").read_bytes()).hexdigest()


def verify():
    manifests = schedule()
    main, wait = map(read, SHA256)
    pilot = matched(main, wait)
    for mode, expected in CODE_SHA.items():
        check(signature(mode) == expected, f"Changed source for {mode}")
    for name, source in (("base200", pilot), ("base1800", [r for r in main if
                                                         r["episode"] not in range(8, 13)])):
        jobs = [json.loads(line) for i in range(7) for line in manifests[name, i].splitlines()]
        keys = [sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16] for j in jobs]
        check(len(keys) == len(source) and set(keys) == {x["id"] for x in source},
              "Manifest does not match trial IDs")
    return manifests


def environment(device):
    env = os.environ.copy()
    env.pop("LIBGL_ALWAYS_SOFTWARE", None)
    env.pop("PYTHONHOME", None)
    env.pop("LD_PRELOAD", None)
    env.update(AIRDIVE_BASE_ROOT=str(ROOT), PYTHONNOUSERSITE="1")
    paths = [str(HERE / "sim"), str(ROOT), env.get("PYTHONPATH", "")]
    env.update(PYTHONPATH=os.pathsep.join(p for p in paths if p), CUDA_VISIBLE_DEVICES="",
               AIRDIVE_DEVICE=device, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=env.get("AIRDIVE_MESA_DEVICE", "0"),
               PYOPENGL_PLATFORM="egl", EGL_PLATFORM="device", GALLIUM_DRIVER="llvmpipe",
               LP_NUM_THREADS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    return env


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=STAGES | PRO_STAGES)
    cli.add_argument("--shard", type=int, choices=range(7))
    cli.add_argument("--run", action="store_true", help="Run the selected shard using local assets")
    cli.add_argument("--device", help="One allocated CUDA device, as visible to the ranker")
    cli.add_argument("--python", type=Path, help="Python executable in the model environment")
    cli.add_argument("--weights", type=Path, help="Local Qwen3.5-4B directory")
    cli.add_argument("--output", type=Path, help="New directory for this shard")
    args = cli.parse_args()
    if args.stage in PRO_STAGES:
        from scripts.pro_report import verify as verify_pro
        _, manifests = verify_pro()
    else:
        manifests = verify()
    if args.stage is None and args.shard is None and not args.run:
        print("Verified 14 manifests, both public dispatch signatures and 2,200 table rows.")
        for mode in CODE_SHA:
            print(mode, "published", CODE_SHA[mode], "recorded", RECORDED_CODE_SHA[mode])
        return
    if args.stage is None or args.shard is None:
        cli.error("select both --stage and --shard")
    name, mode = (STAGES | PRO_STAGES)[args.stage]
    data = manifests[name, args.shard]
    if not args.run:
        sys.stdout.buffer.write(data)
        return
    if not args.device or "," in args.device or not args.python or not args.output or not args.weights:
        cli.error("supply one --device, --python, --weights and a fresh --output")
    if not (args.python.is_file() and os.access(args.python, os.X_OK) and
            (args.weights / "config.json").is_file()):
        cli.error("check ranker Python and local weights")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = args.output / "jobs.jsonl"
    jobs.write_bytes(data)
    env = environment(args.device)
    env["AIRDIVE_MODEL_PYTHON"] = str(args.python.absolute())
    rank = HERE / "rank.sh"
    check(os.access(rank, os.X_OK), "Give experiments/base/rank.sh execute permission")
    command = [sys.executable, "-B", "-u", str(HERE / "runner.py"), mode,
               "--mesa", "--paced", "--jobs", str(jobs), "--output", str(args.output),
               "--python", str(rank), "--weights", str(args.weights.absolute())]
    subprocess.run(command, env=env, check=True)
    cfg = json.loads((args.output / "config.json").read_bytes())
    check(cfg["code"] == CODE_SHA[mode] and cfg["jobs"] == [json.loads(s) for s in data.splitlines()],
          "Runtime configuration differs from the published run")
    for row in cfg["jobs"]:
        key = sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:16]
        record = json.loads((args.output / (key + ".json")).read_bytes())
        check(record.get("job") == row and "error" not in record and
              type(record.get("result", {}).get("success")) is bool, f"Unscored job {key}")


if __name__ == "__main__":
    main()
