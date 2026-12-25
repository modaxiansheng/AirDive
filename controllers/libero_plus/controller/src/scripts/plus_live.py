"""Paced LIBERO-Plus with native corruptions and one live text request per trial."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from unittest.mock import patch

import cv2
import numpy as np

from airdive_fast import evaluate as early
from airdive_v2.planner import Planner
from airdive_v3 import evaluate
from scripts import plus_stratified, plus_visible
from scripts.plus_rules import ROOT, digest, write, v2_results


OUT = ROOT / "results/compare/plus56"


def fingerprint():
    h = sha256(bytes.fromhex(early.fingerprint()) + bytes.fromhex(plus_visible.config()["code"]))
    for name in ("plus_live.py", "rank.sh", "plus_stratified.py"):
        h.update(name.encode()+b"\0"+(ROOT/"scripts"/name).read_bytes())
    return h.hexdigest()


def config():
    return dict(jobs=plus_stratified.jobs(), model="Qwen3.5-4B", mesa=True, paced=True,
                code=fingerprint(), camera="perturbed_agentview_rgbd", transport="live_text_ssh",
                device=os.environ.get("AIRDIVE_DEVICE", "3"))


class Remote(Planner):
    def __init__(self, gpu):
        root = os.environ["AIRDIVE_REMOTE"]
        if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", root) or not re.fullmatch("[0-7]", gpu):
            raise ValueError("Bad remote path or GPU selection")
        self.proc = subprocess.Popen(
            ["ssh", "-T", "-S", "none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=40",
             "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6",
             os.environ["AIRDIVE_REMOTE_HOST"], f"bash '{root}/src-rank/scripts/rank.sh' {gpu}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            code = self.proc.stdout.readline().strip()
            if code != sha256((ROOT/"airdive_v2/planner.py").read_bytes()).hexdigest():
                raise RuntimeError("Remote ranker unavailable or different")
            self.info = self.read()
            if not self.info["ready"] or self.info["model"] != "Qwen3.5-4B":
                raise RuntimeError("Unexpected ranker")
        except BaseException:
            self.close()
            raise

    def predict(self, instruction):
        start = time.perf_counter()
        choice = super().predict(instruction)
        choice.update(request_start_ms=(start-self.clock.start)*1000,
                      reply_ms=(time.perf_counter()-self.clock.start)*1000)
        return choice


@contextmanager
def policy(planner):
    class Timed(evaluate.Clock):
        def __init__(self, env, pace):
            if env.variant != "plus" or not env._wrapped_images:
                raise ValueError("Expected native perturbed Plus input")
            super().__init__(env, pace)
            planner.clock = self

    # Install the visible-only projection last, including inside the prefix.
    with early.fast_policy(), plus_visible.skills(), patch.object(evaluate, "Clock", Timed):
        yield


def main():
    from scripts.audit_rim import software_renderer
    software_renderer()
    cv2.setNumThreads(1)
    cfg = config()
    OUT.mkdir(parents=True, exist_ok=True)
    schedule = OUT/"config.json"
    if schedule.exists() and v2_results.load(schedule) != cfg:
        raise RuntimeError("Different inventory or frozen policy")
    write(schedule, cfg)
    todo = []
    for i, job in enumerate(cfg["jobs"]):
        path = OUT / (digest(job)+".json")
        if not path.exists() or "error" in v2_results.load(path):
            todo.append((i, job, path))
    planner = None
    try:
        for i, job, dest in todo:
            if planner is None or time.monotonic()-started > 810:
                if planner:
                    planner.close()
                start = time.perf_counter()
                planner = Remote(cfg["device"])
                started = time.monotonic()
                write(OUT / f"start-{time.time_ns()}.json", dict(seconds=time.perf_counter()-start,
                      model=planner.info, first_index=i))
            try:
                with policy(planner):
                    raw = evaluate.episode(job, planner, True)
                raw.update(tick_period_p99_ms=float(np.percentile(planner.clock.intervals, 99)*1000)
                           if planner.clock.intervals else None)
            except Exception:
                raw = dict(error=traceback.format_exc())
                write(OUT/f"error-{dest.stem}-{time.time_ns()}.json", dict(job=job, **raw))
                write(dest, dict(job=job, **raw))
                print(raw["error"], flush=True)
                if planner.proc.poll() is not None:
                    raise
                continue
            write(dest, dict(job=job, **raw))
            print(i+1, job["suite"], job["task"], raw["result"]["success"], raw["steps"],
                  raw["first_motion_ms"], raw["model"]["request_ms"], raw["failure"], flush=True)
    finally:
        if planner:
            planner.close()


if __name__ == "__main__":
    main()
