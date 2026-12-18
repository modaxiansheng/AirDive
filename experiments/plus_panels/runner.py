"""One policy, one local text model, one active simulator and unmodified native budgets."""
from hashlib import sha256
from pathlib import Path
import time

import numpy as np

from airdive.run import digest, write
from scripts.plus_refined import skills
from .episode import evaluate
from .server import server


def source_digest():
    root = Path(__file__).resolve().parents[2]
    h = sha256()
    dirs = ("experiments/plus_panels", "airdive", "airdive_transfer", "airdive_v2", "airdive_v3")
    files = [p for name in dirs for p in (root / name).rglob("*.py")]
    files.extend((root / "scripts").glob("plus*.py"))
    files.append(root / "scripts/audit_rim.py")
    for f in sorted(files):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def run(args, schedules):
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    started = time.perf_counter()
    with server(args.llama_server, args.weights, allow_different_server=args.allow_different_server) as model, skills():
        info, request = model
        setup_s = time.perf_counter() - started
        config = dict(model=info, model_setup_s=setup_s, code_sha256=source_digest(),
                      jobs={g: jobs[:args.limit] for g, jobs in schedules.items()},
                      policy="conditional_rewrite", hz=20, mesa_threads=2, model_threads=3)
        write(output / "config.json", config)
        requests = 0
        for group, jobs in config["jobs"].items():
            dst = output / group
            dst.mkdir()
            for i, job in enumerate(jobs):
                uid = digest(job)
                if (output / "pause").exists():
                    raise RuntimeError("Stopped before the next trial")
                try:
                    record, arrays = evaluate(job, request)
                    if record["model"] is not None:
                        if record["model"]["model"] != info["model"]:
                            raise ValueError("Unexpected model reply")
                        requests += 1
                    archive = dst / (uid + ".npz")
                    with archive.open("xb") as stream:
                        np.savez_compressed(stream, **arrays)
                    record.update(index=i, label=group, archive=sha256(archive.read_bytes()).hexdigest(),
                                  server_request_index=requests if record["model"] is not None else None)
                    write(dst / (uid + ".json"), record)
                    print(group, i, uid, record["result"]["success"], record["steps"], record["holds"], flush=True)
                except Exception as exc:
                    write(output / "interrupted.json", dict(group=group, index=i, job=job, exception=type(exc).__name__))
                    raise
    write(output / "complete.json", dict(trials=sum(map(len, config["jobs"].values())), requests=requests))
