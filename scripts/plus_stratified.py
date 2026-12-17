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
