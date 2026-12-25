"""Evaluate revised single-camera skills with one serialized, live language ranker.

Independent local CPU simulators share a single SSH pipe and model on one GPU.
The request clock includes queueing, round trip and inter-process delivery.
CPU-only ablations use separate output directories and no remote connection.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import cv2
import numpy as np

from airdive_v2.planner import Planner
from scripts import plus_live as live, plus_rules as base, plus_stratified, plus_holdout

OUT = base.ROOT / "results/compare/refined56"
RULES = base.ROOT / "results/generalization"
WORKERS = 3


def config(variant):
    from scripts import plus_ground, plus_carry
    h = sha256(bytes.fromhex(live.fingerprint()))
    for file in (__file__, plus_ground.__file__, plus_carry.__file__):
        path = Path(file)
        h.update(path.name.encode()+b"\0"+path.read_bytes())
    jobs = plus_holdout.config()["jobs"] if variant == "layout" else plus_stratified.jobs()
    cfg = dict(live.config(), code=h.hexdigest(), workers=WORKERS, jobs=jobs)
    if variant == "live":
        return dict(cfg, transport="serialized_live_text_ssh")
    if variant not in ("rules", "layout"):
        raise ValueError("Invalid simulation group")
    return dict(cfg, model=None, transport=None, paced=False, device=None)


def directory(variant):
    return {"live": OUT, "rules": RULES/"refined-rules56", "layout": RULES/"refined-unseen28"}[variant]


class Client:
    """One in-flight request per simulation. No batching or result cache."""
    def __init__(self, pipe):
        self.pipe = pipe

    def predict(self, instruction):
        start = time.perf_counter()
        self.pipe.send(("rank", instruction))
        reply = self.pipe.recv()
        now = time.perf_counter()
        reply.update(service_ms=reply["request_ms"], request_ms=1000*(now-start),
                     request_start_ms=1000*(start-self.clock.start),
                     reply_ms=1000*(now-self.clock.start))
        return reply


@contextmanager
def skills():
    from scripts import plus_ground, plus_carry
    with plus_ground.skills(), plus_carry.skills():
        yield


def run_live(job, client):
    class Timed(live.evaluate.Clock):
        def __init__(self, env, pace):
            if env.variant != "plus" or not env._wrapped_images:
                raise ValueError("Missing native Plus perturbations")
            super().__init__(env, pace)
            client.clock = self

    with live.early.fast_policy(), skills(), patch.object(live.evaluate, "Clock", Timed):
        raw = live.evaluate.episode(job, client, True)
    ticks = client.clock.intervals
    if len(ticks) != max(0, raw["steps"]-1):
        raise ValueError("Unexpected control steps")
    raw.update(job=job, tick_period_p99_ms=float(np.percentile(ticks, 99)*1000) if ticks else None)
    return raw


def worker(pipe, variant, cfg):
    from scripts.audit_rim import software_renderer
    software_renderer()
    cv2.setNumThreads(1)
    if cfg != config(variant):
        raise ValueError("Policy changed while launching CPU workers")
    client = Client(pipe)
    folder = directory(variant)
    pipe.send(("ready", None))
    while True:
        job = pipe.recv()
        if job is None:
            break
        uid = base.digest(job)
        try:
            if variant == "live":
                raw = run_live(job, client)
            else:
                with skills():
                    raw = base.episode(job)
            message = (uid, raw["result"]["success"], raw["steps"], raw["first_motion_ms"])
        except Exception:
            raw = dict(job=job, error=traceback.format_exc())
            message = (uid, "error", raw["error"][-160:])
            base.write(folder/f"error-{uid}-{time.time_ns()}.json", raw)
        base.write(folder/(uid+".json"), raw)
        pipe.send(("ready", message))
    pipe.close()


def dispatch(pipes, todo, predict):
    pending = set(pipes)
    jobs = iter(todo)
    completed = 0
    while pending:
        for pipe in wait(pending):
            tag, message = pipe.recv()
            if tag == "rank" and predict is not None:
                pipe.send(predict(message))
            elif tag == "ready":
                if message is not None:
                    completed += 1
                    print(completed, *message, flush=True)
                job = next(jobs, None)
                pipe.send(job)
                if job is None:
                    pending.remove(pipe)
            else:
                raise ValueError("Unexpected worker message")
    if completed != len(todo):
        raise RuntimeError("Incomplete simulation queue")


def run(variant):
    if any(os.environ.get(k) != "1" for k in ("LP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                              "OMP_NUM_THREADS")):
        raise ValueError("Use one Mesa, BLAS and OpenMP thread per simulator")
    cfg, folder = config(variant), directory(variant)
    folder.mkdir(parents=True, exist_ok=True)
    schedule = folder/"config.json"
    if schedule.exists() and base.v2_results.load(schedule) != cfg:
        raise ValueError("Changed source or run configuration")
    base.write(schedule, cfg)
    jobs = cfg["jobs"]
    todo = []
    for job in jobs:
        path = folder/(base.digest(job)+".json")
        if not path.exists() or "error" in base.v2_results.load(path):
            todo.append(job)
    if not todo:
        return
    context = get_context("spawn")
    pipes, workers = [], []
    ranker = predict = None
    try:
        if variant == "live":
            start = time.perf_counter()
            ranker = live.Remote(cfg["device"])
            base.write(folder/f"start-{time.time_ns()}.json", dict(seconds=time.perf_counter()-start,
                       model=ranker.info, remaining=len(todo)))
            predict = lambda text: Planner.predict(ranker, text)
        for _ in range(min(WORKERS, len(todo))):
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, variant, cfg))
            process.start()
            child.close()
            pipes.append(parent)
            workers.append(process)
        dispatch(pipes, todo, predict)
        for proc in workers:
            proc.join(30)
            if proc.exitcode != 0:
                raise RuntimeError("Simulation worker failed")
    finally:
        for pipe in pipes:
            pipe.close()
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
            proc.join()
        if ranker:
            ranker.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("live", "rules", "layout"))
    args = parser.parse_args()
    run(args.variant)


if __name__ == "__main__":
    main()
