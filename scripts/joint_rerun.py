"""Plan, run or audit whole paced LIBERO Joint shards. No model imports here."""
import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from airdive_joint.physical import read_result, require
from scripts.base_report import BUDGET, ROOT
from scripts.base_schedule import schedule
from scripts.joint_libero import STAGES, code_hash
from scripts.reproduce_scores import HASHES


def uid(job):
    return sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]


def key(job):
    return job["suite"], job["task"], job["episode"], job["seed"]


def reference():
    refs = {}
    for name, pro in [("base-paired.csv", False), ("checkpoint/pro-joint.csv", True)]:
        raw = (ROOT / "results" / name).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == HASHES[name], "changed reference " + name)
        for r in csv.DictReader(io.StringIO(raw.decode())):
            suite = r["family"] + "_" + r["axis"] if pro else r["suite"]
            k = (suite, int(r["task"]), int(r["episode"]), int(r["seed"]))
            require(k not in refs, "duplicate reference")
            refs[k] = int(r["success" if pro else "joint_success"])
    return refs


def audit(path, stage, shard, data, code):
    jobs = [json.loads(x) for x in data.splitlines()]
    names = {uid(j) + ".json" for j in jobs} | {"jobs.jsonl", "config.json", "startup.json"}
    require(not path.is_symlink() and {x.name for x in path.iterdir()} == names,
            "incomplete or unexpected shard files")
    require(all(not x.is_symlink() and x.is_file() for x in path.iterdir()), "nonlocal record")
    require((path / "jobs.jsonl").read_bytes() == data, "roster mismatch")
    cfg = json.loads((path / "config.json").read_bytes())
    require(cfg == dict(code=code, jobs=jobs, mode="joint", stage=stage, shard=shard, paced=True),
            "configuration or source fingerprint mismatch")
    startup = json.loads((path / "startup.json").read_bytes())
    info = startup["info"]
    require(info.get("ready") and info.get("gpu") and info["model"].lower() == "qwen3.5-4b"
            and 0 <= startup["seconds"] < math.inf, "startup")
    scores = {}
    for i, j in enumerate(jobs):
        raw = (path / (uid(j) + ".json")).read_bytes()
        row = json.loads(raw)
        family = j["suite"].rsplit("_", 1)[0] if j["variant"] == "pro" else j["suite"]
        require(row["code"] == code and row["mode"] == "joint" and row["cold"] is (i == 0)
                and row["budget"] == BUDGET[family], "wrong controller, startup order or budget")
        item = read_result(raw, j)
        require(item["status"] == "scored", "unscored record")
        cmds, feedback = row["native_commands"], row["gripper_done"]
        require(len(feedback) == len(cmds) == row["steps"] and
                all(type(x[2]) is bool for x in feedback) and not any(x[2] for x in feedback[:-1])
                and bool(feedback and feedback[-1][2]) is item["success"], "native termination")
        require(sha256(b"".join(bytes.fromhex(c[2]) for c in cmds)).hexdigest() == row["native_sha"],
                "native command digest")
        scores[key(j)] = int(item["success"])
    require(len(scores) == len(jobs), "duplicate run")
    return scores


def launch(args, stage, shard, target, locks):
    cmd = [sys.executable, "-B", "-u", "-m", "scripts.joint_libero", "--mode", "joint",
           "--stage", stage, "--shard", str(shard), "--run", "--device", args.device,
           "--python", str(args.python.absolute()), "--weights", str(args.weights.absolute()),
           "--output", str(target)]
    subprocess.run(cmd, cwd=ROOT, check=True, pass_fds=locks)


def lock(stack, path):
    import fcntl
    f = stack.enter_context(path.open("a"))
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Already running: {path}")
    return f.fileno()


def process(args, locks):
    refs = reference() if args.audit else {}
    code = code_hash("joint")
    runs = {}
    complete = {}
    total = 0
    for (stage, shard), data in {**schedule(), **schedule(True)}.items():
        if not (args.stage == "all" or stage.startswith(args.stage)):
            continue
        if args.shard is not None and shard != args.shard:
            continue
        label = f"{stage}-{shard}"
        base = args.output / label
        n = len(data.splitlines())
        total += n
        entry = runs[label] = dict(expected=n, complete=False)
        attempt = 1
        while True:
            target = base / f"attempt-{attempt:04}"
            if not target.exists():
                break
            try:
                rows = audit(target, stage, shard, data, code)
            except (ValueError, TypeError, IndexError, AttributeError, KeyError, OverflowError) as exc:
                print(f"Preserving rejected attempt {target}: {exc}", file=sys.stderr)
                attempt += 1
                continue
            entry.update(complete=True, attempt=attempt)
            break
        if not entry["complete"] and args.run:
            print(f"Running {target}", flush=True)
            launch(args, stage, shard, target, locks)
            rows = audit(target, stage, shard, data, code)
            entry.update(complete=True, attempt=attempt)
        if entry["complete"]:
            require(not complete.keys() & rows.keys(), "overlapping shards")
            complete.update(rows)
            entry["wins"] = sum(rows.values())
            if args.audit:
                entry["published_wins_on_matched"] = sum(refs[k] for k in rows)
        if not args.audit:
            print(label, n, "verified" if entry["complete"] else f"planned {target}")
    if args.audit:
        changes = [dict(suite=k[0], task=k[1], episode=k[2], seed=k[3], published=refs[k], rerun=v)
                   for k, v in sorted(complete.items()) if refs[k] != v]
        report = dict(shards=runs, complete=len(complete) == total, requested=total, scored=len(complete),
                      rerun_wins=sum(complete.values()), published_wins_on_matched=sum(refs[k] for k in complete),
                      gains=sum(x["rerun"] for x in changes), losses=sum(x["published"] for x in changes),
                      changed_episodes=changes)
        for group in ("base", "pro"):
            parts = [v for label, v in runs.items() if label.startswith(group)]
            if parts:
                report[group] = dict(requested=sum(v["expected"] for v in parts),
                                     scored=sum(v["expected"] for v in parts if v["complete"]),
                                     rerun_wins=sum(v.get("wins", 0) for v in parts),
                                     published_wins_on_matched=sum(
                                         v.get("published_wins_on_matched", 0) for v in parts))
        print(json.dumps(report, indent=2))
        return 0 if report["complete"] else 1
    print(f"{len(complete)}/{total} episodes verified in complete shards.")
    return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("all", "base", "pro") + STAGES, default="all")
    cli.add_argument("--shard", type=int, choices=range(7))
    cli.add_argument("--output", type=Path, default=ROOT / "runs/joint")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--audit", action="store_true")
    cli.add_argument("--device")
    cli.add_argument("--python", type=Path)
    cli.add_argument("--weights", type=Path)
    args = cli.parse_args()
    args.output = args.output.resolve()
    with ExitStack() as stack:
        locks = ()
        if args.run:
            if not (__debug__ and args.device and args.device.isdecimal() and args.python and args.weights):
                cli.error("--run requires assertions, one numeric --device, --python and --weights")
            if args.output.is_relative_to((ROOT / "results").resolve()):
                cli.error("choose a separate local output outside results/")
            args.device = str(int(args.device))
            args.output.mkdir(parents=True, exist_ok=True)
            locks = (lock(stack, args.output / ".joint.lock"),
                     lock(stack, Path("/tmp") / f"airdive-{os.getuid()}-joint-{args.device}.lock"))
        return process(args, locks)


if __name__ == "__main__":
    sys.exit(main())
