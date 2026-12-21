"""Extract the numeric trace of the CPU diagnostics and compare with the published verdicts."""
import argparse
import csv
import json
from pathlib import Path
import re
import math

from scripts.joint_rerun import reference, key
from airdive_joint.physical import COLUMNS


def check(value, label):
    if not value:
        raise ValueError(label)


def process(source, out):
    refs = reference()
    rows, traces = [], {}
    for name in ("base", "pro", "dispatch"):
        data = json.loads((source / (name + "-trace.json")).read_bytes())
        info = data["diagnostic"]
        job = info["job"]
        result = data["execution"]
        check(info["hardware"] == "cpu" and not info["physics_only"] and info["formal_credit"] == 0,
              "Expected CPU rollouts with zero benchmark credit")
        check(result["model_ran"] and result["model_used_for_dispatch"] is info["rank_used"], "model use")
        check(info["native_success"] is result["result"]["success"], "native result")
        check(data["worker"]["device"] == "cpu" and result["trace"]["columns"] == COLUMNS, "worker")
        values = result["trace"]["values"]
        check(len(values) == result["steps"] == info["steps"] <= result["budget"], "steps")
        for i, row in enumerate(values, 1):
            check(len(row) == len(COLUMNS) and row[0] == i and
                  all(x is None or isinstance(x, (float, int)) and math.isfinite(x) for x in row[:-1])
                  and re.fullmatch(r"[a-z_ ]{1,45}", row[-1]), "invalid event")
        check(re.fullmatch(r"[0-9a-f]{64}", result["native_sha"]), "action digest")
        check(type(info["model_ms"]) in (float, int) and 0 < info["model_ms"] < math.inf, "model time")
        check(key(job) in refs and job["variant"] in ("base", "pro"), "unknown published start")
        summary = dict(case=name, suite=job["suite"], task=job["task"], episode=job["episode"],
                       seed=job["seed"], steps=len(values), model_ms=round(info["model_ms"], 3),
                       rank_used=int(info["rank_used"]), native_success=int(info["native_success"]),
                       reference_success=refs[key(job)], formal_credit=0, commands_sha256=result["native_sha"])
        rows.append(summary)
        traces[name] = values
    out.mkdir(parents=True, exist_ok=False)
    with (out / "episodes.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "feedback.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", *COLUMNS])
        for name, values in traces.items():
            writer.writerows([name, *row] for row in values)
    print("Native verdicts agreeing with the historical run",
          sum(r["native_success"] == r["reference_success"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    process(args.source, args.out)
