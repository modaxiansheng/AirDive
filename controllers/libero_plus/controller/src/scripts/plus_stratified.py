"""Run the frozen visible RGB-D rules on the fixed stratified LIBERO-Plus roster."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
import traceback

from scripts import plus_rules as base, plus_visible as visible


OUT = base.ROOT/"results/smoke/stratified56"
MANIFEST = base.ROOT/"configs/smoke/stratified56.jsonl"


def perturbation(job):
    suite, task = job["suite"], job["task"]
    bounds = base.libero_jobs.PLUS_SMOKE.get(suite)
    if (job["variant"] != "plus" or not bounds or type(task) is not int
            or not 0 <= task < base.libero_jobs.PLUS_COUNTS[suite]):
        raise ValueError("Invalid Plus task")
    return base.CHANGES[bisect_right(bounds, task)-1]


def jobs():
    rows = base.libero_inventory.jsonl(MANIFEST)
    cells = Counter((j["suite"], perturbation(j)) for j in rows)
    if (len({base.digest(j) for j in rows}) != 56 or len(cells) != 28
            or set(cells.values()) != {2} or any(j["episode"] != 0 or j["seed"] != 0 for j in rows)):
        raise ValueError("Expected two distinct seed-zero instances per family and perturbation")
    return rows


def config():
    return dict(visible.config(), jobs=jobs(), launcher_sha=sha256(Path(__file__).read_bytes()).hexdigest())


def audit(folder, cfg):
    summary = visible.audit(folder, cfg)
    _, rows = base.v2_results.read_run(folder, cfg["jobs"], verify=True)
    summary["per_perturbation"] = base.v2_results.by_group(rows, perturbation)
    return summary


def run_shard(folder, entries):
    from scripts.audit_rim import software_renderer
    software_renderer()
    with visible.skills():
        for index, job in entries:
            path = folder/(base.digest(job)+".json")
            if path.exists():
                continue
            try:
                row = base.episode(job)
            except Exception:
                row = dict(job=job, error=traceback.format_exc())
            base.write(path, row)
            print(index, job["suite"], job["task"], row.get("result", {}).get("success"),
                  row.get("failure"), row.get("error", "")[-180:], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    folder, cfg = args.output, config()
    if not args.audit:
        if any(os.environ.get(key) != "1" for key in ("LP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")):
            parser.error("Set Mesa, BLAS and OpenMP to one CPU thread each")
        folder.mkdir(parents=True, exist_ok=True)
        schedule = folder/"config.json"
        if schedule.exists():
            if base.v2_results.load(schedule) != cfg:
                raise ValueError("Cannot combine different protocols")
        else:
            base.write(schedule, cfg)
        entries = list(enumerate(cfg["jobs"], start=1))
        if args.workers == 1:
            run_shard(folder, entries)
        else:
            with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
                futures = [pool.submit(run_shard, folder, chunk) for chunk in (entries[:28], entries[28:])]
                for future in futures:
                    future.result()
    summary = audit(folder, cfg)
    if args.audit:
        if summary != base.v2_results.load(folder/"summary.json"):
            raise ValueError("Summary differs from the raw traces")
    else:
        base.write(folder/"summary.json", summary)
    print(summary["successes"], summary["episodes"], summary["errors"], summary["per_perturbation"])


if __name__ == "__main__":
    main()
