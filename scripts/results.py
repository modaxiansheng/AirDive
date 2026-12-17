"""Produce a compact CSV and JSON summary, strictly from the recorded schedules."""
import csv
import json
from pathlib import Path
from airdive.report import read, stats
from scripts.compare import compare

ROOT = Path(__file__).resolve().parents[1] / "results"


def object_coverage(first, extra):
    """Combine two disjoint batches at a single initial state, keeping the original runs."""
    config, a = read(first)
    second, b = read(extra)
    if any(config[k] != second[k] for k in ("weights","device","code","size","mode","max_plans")):
        raise ValueError("incompatible Object batches")
    by_task = {}
    for root, rows in ((first, a), (extra, b)):
        for uid, row in rows.items():
            j = row["job"]
            if j["suite"] != "libero_object":
                continue
            task = j["task"]
            if (j["variant"], j["seed"], j["episode"]) != ("base", 1, 1) or task in by_task:
                raise ValueError("wrong initial state or repeated Object task")
            by_task[task] = (root.name, uid, row)
    if set(by_task) != set(range(10)):
        raise ValueError("incomplete Object schedule")
    tasks = []
    for task, (name, uid, row) in sorted(by_task.items()):
        plans = row.get("plans") or [{}]
        tasks.append(dict(task=task, run=name, uid=uid, instruction=plans[0].get("instruction"),
                          success=row.get("result",{}).get("success")))
    return dict(initial_state=1, seed=1, mode=config["mode"], code=config["code"], tasks=tasks,
                **stats(row for _, _, row in by_task.values()))


def main():
    summary = {}
    records = []
    for path in sorted(ROOT.glob("*/schedule.json")):
        label = path.parent.name
        config, rows = read(path.parent)
        summary[label] = dict(code=config["code"], mode=config["mode"],
                              model=Path(config["weights"]).name,
                              device=config["device"], **stats(rows.values()))
        for uid,row in rows.items():
            job = row["job"]
            status = "missing" if row.get("missing") else "error" if "error" in row else "complete"
            outcome = row.get("result", {})
            records.append(dict(run=label,uid=uid, mode=config["mode"],state=status,
                suite=job["suite"], variant=job.get("variant", job.get("config","")),
                task=job["task"], episode=job["episode"], seed=job["seed"],
                success=outcome.get("success"), native_score=outcome.get("score"),
                steps=row.get("steps"), budget=row.get("budget"),
                first_command_ms=row.get("first_move_ms"), policy_s=row.get("seconds"),
                reset_s=row.get("reset_s"),episode_s=row.get("end_to_end_s"),
                plans=len(row.get("plans", [])),
                rejected=sum("rejected" in p for p in row.get("plans", []))))
    if not records:
        raise RuntimeError("No local schedule files")
    with (ROOT/"episodes.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    pair = [ROOT/("heldout-base-"+mode) for mode in ["stream","serial"]]
    if all(d.is_dir() for d in pair):
        (ROOT/"base-speed.json").write_text(json.dumps(compare(*pair),indent=2)+"\n")
    extra = ROOT / "object-extra"
    if pair[0].is_dir() and (extra / "schedule.json").exists():
        data = object_coverage(pair[0], extra)
        (ROOT/"object-coverage.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__ == "__main__":
    main()
