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


GRID_SHA256 = "589a6643949facb69113cfebda30715cb099700d6b0ef0c77f9627136307b058"


def jobs():
    roster = os.environ.get("AIRDIVE_PLUS_ROSTER", "stratified56")
    if roster not in ("stratified56", "plus280"):
        raise ValueError("Unknown LIBERO-Plus roster")
    path = MANIFEST.with_name(roster + ".jsonl")
    if roster == "plus280" and sha256(path.read_bytes()).hexdigest() != GRID_SHA256:
        raise ValueError("Unexpected LIBERO-Plus grid digest")
    rows = base.libero_inventory.jsonl(path)
    per_cell = 10 if roster == "plus280" else 2
    cells = Counter((j["suite"], perturbation(j)) for j in rows)
    if (len({base.digest(j) for j in rows}) != 28*per_cell or len(cells) != 28
            or set(cells.values()) != {per_cell} or any(j["episode"] != 0 or j["seed"] != 0 for j in rows)):
        raise ValueError("Expected a balanced grid of distinct seed-zero instances")
    return rows


def config():
    return dict(visible.config(), jobs=jobs(), launcher_sha=sha256(Path(__file__).read_bytes()).hexdigest())


def audit(folder, cfg):
    summary = visible.audit(folder, cfg)
    _, rows = base.v2_results.read_run(folder, cfg["jobs"], verify=True)
    summary["per_perturbation"] = base.v2_results.by_group(rows, perturbation)
    return summary
