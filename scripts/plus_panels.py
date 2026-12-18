"""Audit the two LIBERO-Plus panels or run the paced CPU policy on the frozen jobs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path

from scripts.base_report import ROOT, BUDGET, check, percentile
from scripts.plus_report import CHANGES

GROUPS = ("dev", "new")
JOBS = {
    "dev": ("plus280.jsonl", "589a6643949facb69113cfebda30715cb099700d6b0ef0c77f9627136307b058"),
    "new": ("plus-new280.jsonl", "9ea732c3364fff05dcadb94ebe18b4ebe0992dd6291fae3046cc80d69a88ade2"),
}
INPUTS = {
    "dev": "3472767a3c52b58181d7d486371c12bdabc782fe3db3522a4d883ac5812292ff",
    "new": "0ee51b2178901823c668ff943631bb0380129985b0285097ffc39da2c93206da",
}
TABLE = "895f42b613a9cc199f891bb522f546fca40f211f33e7c03748aa8eb0acda40a1"
FIELDS = "uid group suite task episode seed change success motion_ms duration_s called steps holds".split()


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def verified(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    check(sha256(data).hexdigest() == expected, "Unexpected digest for " + path.name)
    return data.decode("utf-8")


def roster(group, root=ROOT):
    name, expected = JOBS[group]
    rows = verified(root / "configs/smoke" / name, expected)
    jobs = [json.loads(line) for line in rows.splitlines()]
    check(len(jobs) == 280 and len({digest(j) for j in jobs}) == 280, "Wrong panel size")
    for j in jobs:
        check(set(j) == {"variant", "suite", "task", "episode", "seed"} and j["variant"] == "plus"
              and j["suite"] in BUDGET and j["episode"] == j["seed"] == 0 and j["task"] >= 0,
              "Unexpected policy input")
    return jobs


def validate(records, schedules):
    check(len(records) == 560, "Expected two complete panels")
    seen = set()
    result = {}
    for offset, group in enumerate(GROUPS):
        rows = []
        section = records[280*offset:280*(offset+1)]
        for raw, job in zip(section, schedules[group], strict=True):
            r = dict(raw)
            check(list(r) == FIELDS and r["group"] == group, "Invalid panel or header")
            for key in ("task", "episode", "seed", "success", "called", "holds", "steps"):
                r[key] = int(r[key])
            check(all(r[k] == job[k] for k in ("task", "episode", "seed", "suite"))
                  and r["uid"] == digest(job)[:16] and r["uid"] not in seen, "Unexpected job")
            seen.add(r["uid"])
            check(r["success"] in (0, 1) and r["called"] in (0, 1), "Nonbinary flag")
            check(0 <= r["holds"] <= r["steps"] <= BUDGET[r["suite"]] and
                  (r["called"] or not r["holds"]), "Invalid holds or action budget")
            r["duration_s"] = float(r["duration_s"])
            check(math.isfinite(r["duration_s"]) and r["duration_s"] > 0, "Invalid duration")
            r["motion_ms"] = None if r["motion_ms"] == "" else float(r["motion_ms"])
            if r["motion_ms"] is not None:
                check(r["steps"] and 0 <= r["motion_ms"] <= 1000*r["duration_s"] + .01,
                      "Invalid first motion")
            rows.append(r)
        cells = Counter((r["suite"], r["change"]) for r in rows)
        check(cells == Counter({(s, c): 10 for s in BUDGET for c in CHANGES}), "Unbalanced panel")
        result[group] = rows
    return result


def load(root=ROOT):
    text = verified(root / "results/checkpoint/plus-panels.csv", TABLE)
    return validate(list(csv.DictReader(io.StringIO(text))), {g: roster(g, root) for g in GROUPS})


def metrics(rows):
    times = [r["motion_ms"] for r in rows]
    return dict(scored=len(rows), wins=sum(r["success"] for r in rows),
                model_requests=sum(r["called"] for r in rows),
                no_motion=times.count(None), motion_p95_ms=percentile(times, .95),
                no_task_segment=sum(r["steps"] == r["holds"] for r in rows),
                success_with_motion_by_100ms=sum(r["success"] for r in rows
                                                if r["motion_ms"] is not None and r["motion_ms"] <= 100),
                wins_by_change={c: sum(r["success"] for r in rows if r["change"] == c) for c in CHANGES})


def native(args):
    if not __debug__:
        raise RuntimeError("This evaluator requires Python runtime checks")
    os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                      LIBGL_ALWAYS_SOFTWARE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      GGML_VK_VISIBLE_DEVICES="-1", VK_ICD_FILENAMES="/dev/null",
                      LP_NUM_THREADS="2", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from scripts.audit_rim import software_renderer
    software_renderer()
    from experiments.plus_panels.inputs import fingerprints
    groups = GROUPS if args.run in (None, "both") else (args.run,)
    schedules = {g: roster(g) for g in groups}
    for group, jobs in schedules.items():
        check(digest(fingerprints(jobs)) == INPUTS[group], "Changed Plus assets in " + group)
        print("Verified inputs", group, len(jobs), flush=True)
    if not args.run:
        return

    from experiments.plus_panels.runner import run
    run(args, schedules)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--check-inputs", action="store_true", help="Check the installed suite and software EGL")
    action.add_argument("--run", choices=(*GROUPS, "both"), help="Start native CPU evaluation")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--allow-different-server", action="store_true")
    cli.add_argument("--output", type=Path, help="New directory for an independent run")
    cli.add_argument("--limit", type=int, help="First N jobs per panel, for smoke testing")
    args = cli.parse_args()
    if args.run:
        if not all((args.weights, args.llama_server, args.output)):
            cli.error("--run needs --weights, --llama-server and --output")
        if args.limit is not None and not 1 <= args.limit <= 280:
            cli.error("--limit must be between 1 and 280")
        if args.output.exists():
            cli.error("--output must be a new directory")
    elif args.weights or args.llama_server or args.output or args.limit is not None or args.allow_different_server:
        cli.error("Evaluation options require --run")
    if args.run or args.check_inputs:
        native(args)
    else:
        print(json.dumps({g: metrics(rows) for g, rows in load().items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
