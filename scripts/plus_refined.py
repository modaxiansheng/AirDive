"""A local ranker and three independent CPU simulators."""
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

from scripts import plus_live as live, plus_rules as base, plus_stratified

OUT = base.ROOT / "results/compare/refined56"
RULES = base.ROOT / "results/generalization"
WORKERS = 3


def config(variant):
    from scripts import plus_ground, plus_carry
    h = sha256(bytes.fromhex(live.fingerprint()))
    for file in (__file__, plus_ground.__file__, plus_carry.__file__):
        path = Path(file)
        h.update(path.name.encode()+b"\0"+path.read_bytes())
    jobs = plus_stratified.jobs()
    cfg = dict(live.config(), code=h.hexdigest(), workers=WORKERS, jobs=jobs)
    if variant == "live":
        return dict(cfg, transport="loopback")
    if variant not in ("rules",):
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
