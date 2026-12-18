"""One paced episode. Run one simulator at a time per process."""
from contextlib import ExitStack, contextmanager
from functools import partial
from time import perf_counter
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from airdive.adapters import libero
from airdive_transfer import evaluate as transfer
from airdive_v2.planner import Planner
from airdive_v3 import evaluate as ev
from scripts import libero_overlap as baseline
from . import joint, revision, libero_candidate_measure as telemetry
from . import libero_snapshot as snapshot, libero_pose_reach as reach
from .combined import integrated
from .frame_reuse import cached_drawer


@contextmanager
def policy(mode, record):
    """Keep the original Base dispatch isolated from the shared recovery policy."""
    with ExitStack() as stack:
        stack.enter_context(transfer.transfer_skills())
        if mode == "pose":
            for module in (telemetry, snapshot, reach, reach.first):
                stack.enter_context(patch.object(module, "original", baseline))
            stack.enter_context(patch.object(snapshot, "_episode", baseline.episode))
        elif mode in ("joint", "ready", "reuse", "reuse-ready"):
            if mode in ("ready", "reuse-ready"):
                dispatch = partial(snapshot._episode, ready_only=True)
                stack.enter_context(patch.object(snapshot, "_episode", dispatch))
            stack.enter_context(integrated(True, record))
            stack.enter_context(revision.use(True))
            stack.enter_context(joint.apply(True, record))
            if mode in ("reuse", "reuse-ready"):
                stack.enter_context(cached_drawer(record))
        else:
            raise ValueError("unknown controller")
        yield


def episode(job, planner, mode, *, audit_request=False):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    if (type(planner) is not Planner or planner.proc.poll() is not None
            or not planner.info.get("ready") or not planner.info.get("gpu")
            or planner.info.get("model", "").lower() != "qwen3.5-4b"):
        raise RuntimeError("expected a live Qwen3.5-4B worker")
    record = dict(checkpoint={}, events=[])
    reset = libero.Libero.reset
    logs, trace = [], []

    starts, checks, requests = [], [], []
    predict = planner.predict
    choose = snapshot.original._choose_order

    def once(text):
        if requests or planner.proc.poll() is not None:
            raise RuntimeError("expected a single live request")
        requests.append(sha256(text.encode()).hexdigest())
        return predict(text)

    def observe_choice(future, require_reply):
        if checks or require_reply:
            raise RuntimeError("unexpected ordering gate")

        class Watch:
            def done(self):
                ready = future.done()
                checks.append(dict(ready=ready, at_ms=1000*(perf_counter()-starts[0])))
                return ready

            def result(self):
                return future.result()

        return choose(Watch(), require_reply)

    class Recorded(ev.Clock):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            starts.append(self.start)

        def step(self, action):
            cmd = np.asarray(action).copy()
            raw = super().step(action)
            logs.append([cmd.dtype.str, cmd.shape, cmd.tobytes().hex()])
            trace.append([*raw[0]["robot0_gripper_qpos"].tolist(), bool(raw[2])])
            return raw

    def observe(env):
        obs = reset(env)
        from OpenGL import GL
        record["renderer"] = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in record["renderer"].lower():
            raise RuntimeError("expected Mesa llvmpipe")
        c = obs.camera
        record["vision_sha"] = sha256(b"".join(t.tobytes() for t in (c.rgb, c.depth, c.K, c.T))).hexdigest()
        return obs

    with (patch.object(libero.Libero, "reset", observe), patch.object(ev, "Clock", Recorded),
          policy(mode, record), ExitStack() as watches):
        if mode == "reuse-ready" or audit_request:
            watches.enter_context(patch.object(planner, "predict", once))
        if mode == "reuse-ready":
            watches.enter_context(patch.object(snapshot.original, "_choose_order", observe_choice))
        measure = telemetry.run_base if mode == "pose" else telemetry.measure
        row = measure(job, planner, True, registry="transfer", dispatch="overlap", variant="pose")
    if mode == "reuse-ready" or audit_request:
        if len(starts) != 1 or len(requests) != 1 or planner.proc.poll() is not None:
            raise RuntimeError("incomplete live request")
        row.update(requests=requests, ready_checks=checks)
    row.update(record, job=job, native_commands=logs, gripper_done=trace)
    if len(trace) != len(logs) or len(logs) != row["steps"] or row["steps"] > row["budget"]:
        raise RuntimeError("incomplete action trace")
    if any(t[-1] for t in trace[:-1]) or bool(trace and trace[-1][-1]) != row["result"]["success"]:
        raise RuntimeError("native termination mismatch")
    if sha256(b"".join(bytes.fromhex(t[2]) for t in logs)).hexdigest() != row["native_sha"]:
        raise RuntimeError("native action mismatch")
    return row
