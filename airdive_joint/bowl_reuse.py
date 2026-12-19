"""One extra read of an approved overhead frame for bowl transfers.

The fallback for a larger rim may request the same image after the standard
bowl handler declines it. Install inside a single episode, after the transfer
registry and before the visual assessment. Use one simulator thread per process.
"""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from threading import get_ident
from unittest.mock import patch

import numpy as np

from airdive_transfer import bowls as skill
from airdive_v3 import evaluate
from . import libero_snapshot as snapshot


def _arrays(obs):
    c = obs.camera
    return (c.rgb, c.depth, c.K, c.T)


def _sealed(a):
    if type(a) is not np.ndarray or a.dtype.kind not in "buif" or not a.size:
        return False
    while isinstance(a, np.ndarray):
        if a.flags.writeable:
            return False
        a = a.base
    return type(a) is bytes


def _meta(a):
    return id(a), a.shape, a.strides, a.dtype.str


def _top(obs):
    """Snapshot views share only byte-backed, read-only arrays."""
    data = _arrays(obs)
    if not all(_sealed(a) for a in data):
        return None
    return tuple(map(_meta, data)), float(obs.table_z).hex()


def _primary(obs):
    """Compare the live default image and gripper state without a hash."""
    data = _arrays(obs)
    if not all(type(a) is np.ndarray and a.dtype.kind in "buif" and a.size for a in data):
        return None
    return (obs.instruction, float(obs.table_z).hex(),
            tuple((_meta(a), a.tobytes()) for a in data),
            tuple((k, float(arm.opening).hex(), _meta(arm.xyz), arm.xyz.tobytes())
                  for k, arm in sorted(obs.arms.items())))


@contextmanager
def approved_bowls(record, *, enabled=True, second_view=True, geometry=True):
    """Reuse only during the approved transfer handler, never across steps.

    Set second_view to let the fallback read the same immutable overhead image
    once more. Set geometry to copy the preview's locations for the same image.
    The flags can be tested independently. On exit, record["bowl_cache"] holds
    event counts. The original snapshot consumer still checks the first read.
    """
    if not enabled or not (second_view or geometry):
        yield
        return
    owner = get_ident()
    counts = Counter()
    prior = snapshot.VerifiedFrame.check
    handle = skill.handle
    pending = observed = None

    def check(frame, assess, obs, env, text):
        nonlocal pending, observed
        pending = observed = None
        try:
            direct, evidence = prior(frame, assess, obs, env, text)
            if (direct == "bowls" and frame.saved is not None and env.steps == 0
                    and get_ident() == owner and evidence.get("extra_view")):
                saved = frame.saved
                sensor, primary, step, z, thread, image = saved
                top = _top(image)
                base = _primary(obs)
                if (top is not None and base is not None and step == 0 and thread == owner
                        and sensor is env and primary is obs and obs.table_z == z):
                    entry = None
                    if observed is not None and observed[0] == top:
                        entry = observed[1]
                    pending = (frame, saved, text, base, top, entry)
                    counts["approved"] += 1
            return direct, evidence
        finally:
            observed = None

    def wrapped(obs, servo, text):
        nonlocal pending, observed
        if get_ident() != owner:
            return handle(obs, servo, text)
        ticket, pending = pending, None
        locate = skill.base.locate
        if isinstance(servo, evaluate.Preview):
            if not geometry or servo.env.steps != 0:
                return handle(obs, servo, text)

            def note(image):
                nonlocal observed
                result = locate(image)
                if image is not obs and get_ident() == owner:
                    key = _top(image)
                    if key is not None:
                        # Keep the arrays alive so another frame cannot reuse their IDs.
                        observed = (key, deepcopy(result), _arrays(image))
                return result

            # Do not shortcut the routing assessment or change the visual vote.
            with patch.object(skill.base, "locate", note):
                return handle(obs, servo, text)

        if ticket is None:
            return handle(obs, servo, text)
        frame, saved, command, primary, key, scene = ticket
        sensor, origin, step, z, thread, image = saved

        def valid():
            return (get_ident() == thread == owner and not servo.done and text == command
                    and servo.env is sensor and sensor.steps == step == 0 and obs is origin
                    and z == obs.table_z and _top(image) == key and _primary(obs) == primary)

        if frame.saved is not saved or not valid():
            counts["rejected"] += 1
            return handle(obs, servo, text)

        read = skill.view.overhead
        requests = 0
        first = None
        active = True

        def camera(env, observation, **kwargs):
            nonlocal requests, first, active
            requests += 1
            if (not active or requests > 2 or kwargs or env is not sensor or
                    observation is not obs or not valid()):
                active = False
                counts["fallback"] += 1
                return read(env, observation, **kwargs)
            if requests == 1:
                hits = frame.hits
                first = read(env, observation)
                active = (frame.hits == hits + 1 and frame.saved is None and
                          _top(first) == key and valid())
                return first
            if (not second_view or frame.saved is not None or _top(first) != key):
                active = False
                return read(env, observation)
            frame.hits += 1
            counts["additional_snapshot_hits"] += 1
            return snapshot._view(image)

        def objects(source):
            nonlocal scene
            if (not active or not geometry or first is None or source is obs
                    or not valid() or _top(source) != key):
                return locate(source)
            if scene is None:
                result = locate(source)
                scene = deepcopy(result)
                return result
            # Augmentation mutates the result, so every caller gets its own copy.
            counts["locate_hits"] += 1
            return deepcopy(scene)

        with patch.object(skill.view, "overhead", camera), patch.object(skill.base, "locate", objects):
            return handle(obs, servo, text)

    try:
        with patch.object(snapshot.VerifiedFrame, "check", check), patch.object(skill, "handle", wrapped):
            yield
    finally:
        pending = observed = None
        record["bowl_cache"] = dict(counts)
