"""Reuse a validated overhead image only until the first simulation step.

Opt-in variant of scripts.libero_overlap with the transfer registry. No change
to the model call, criterion for direct execution, or physical action order.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import get_ident
from unittest.mock import patch

import numpy as np

from . import libero_overlap as original


def _readonly(values):
    """Give subscribers an immutable photo with no writable NumPy aliases."""
    values = np.asarray(values)
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def _snapshot(frame):
    camera = frame.camera
    data = {name: _readonly(getattr(camera, name)) for name in ("rgb", "depth", "K", "T")}
    poses = {k: replace(v, xyz=_readonly(v.xyz)) for k, v in frame.arms.items()}
    return replace(frame, camera=replace(camera, **data), arms=poses)


def _view(frame):
    return replace(frame, camera=replace(frame.camera),
                   arms={k: replace(v) for k, v in frame.arms.items()})


class VerifiedFrame:
    """One preview/dispatch pair with exact sensor, frame and step matching."""

    def __init__(self):
        self.saved = None
        self.hits = 0

    def check(self, assess, obs, env, text):
        self.saved = None
        render = original.native_eval.overhead
        step, z, thread = env.steps, obs.table_z, get_ident()
        image = None

        def capture(sensor, observation, **kwargs):
            nonlocal image
            image = None
            raw = render(sensor, observation, **kwargs)
            if (sensor is env and observation is obs and not kwargs and env.steps == step
                    and obs.table_z == z and get_ident() == thread):
                image = _snapshot(raw)
                return _view(image)
            return raw

        with patch.object(original.native_eval, "overhead", capture):
            direct, evidence = assess(obs, env, text)
        if (direct is not None and image is not None and env.steps == step
                and evidence["extra_view"] and obs.table_z == z):
            self.saved = env, obs, step, z, thread, image
        return direct, evidence

    def consume(self, render, sensor, observation, **kwargs):
        # Consume at most once. A mismatch or an exception also evicts the frame.
        saved, self.saved = self.saved, None
        if saved is not None:
            env, obs, step, z, thread, image = saved
            if (sensor is env and observation is obs and not kwargs and env.steps == step
                    and obs.table_z == z and get_ident() == thread):
                self.hits += 1
                return _view(image)
        return render(sensor, observation, **kwargs)


@contextmanager
def reuse():
    """Install inside one transfer_skills() scope on the simulator thread."""
    cache = VerifiedFrame()
    assess = original.assess

    def check(obs, env, text):
        return cache.check(assess, obs, env, text)

    def wrap(render):
        def read(sensor, observation, **kwargs):
            return cache.consume(render, sensor, observation, **kwargs)
        return read

    with ExitStack() as stack:
        stack.enter_context(patch.object(original, "assess", check))
        for module in (original.view, original.compound, original.groceries):
            stack.enter_context(patch.object(module, "overhead", wrap(module.overhead)))
        try:
            yield cache
        finally:
            cache.saved = None


def episode(job, planner, pace, *, registry, dispatch):
    if registry != "transfer" or dispatch != "overlap":
        raise ValueError("requires the transfer registry and overlap dispatch")
    with reuse() as frame:
        row = _episode(job, planner, pace, registry=registry, dispatch=dispatch)
        row["same_step_reuse"] = frame.hits
        return row


_episode = original.episode
_fingerprint = original.fingerprint


def fingerprint(*args, **kwargs):
    return sha256(bytes.fromhex(_fingerprint(*args, **kwargs)) + Path(__file__).read_bytes()).hexdigest()
