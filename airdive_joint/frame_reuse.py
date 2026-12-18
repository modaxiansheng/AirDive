"""Reuse drawer geometry from one zero-step preview on the simulator thread."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from threading import get_ident
from unittest.mock import patch

import numpy as np


def fingerprint(obs):
    """Hash the pixels, depth, calibration, instruction, table and gripper state."""
    camera = obs.camera
    digest = sha256()
    digest.update(repr((obs.instruction, float(obs.table_z))).encode())
    for field in (camera.rgb, camera.depth, camera.K, camera.T):
        array = np.asarray(field)
        if array.dtype.kind not in "buif" or array.size == 0:
            return None
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    for side, arm in sorted(obs.arms.items()):
        digest.update(repr((side, float(arm.opening), arm.xyz.tolist())).encode())
    return digest.digest()


@contextmanager
def cached_drawer(record):
    """Wrap joint.apply within a single episode. Never share actions or responses.

    The skill registry is process-global. Run only one simulator in a process.
    A preview intercepted at its first waypoint can lend pure geometry to the
    next call if that call still sees the very same observation before step one.
    """
    from airdive_v3 import bowls, evaluate, fixtures
    from . import follow

    metrics = Counter()
    saved = None
    owner = get_ident()
    original = fixtures.drawer

    def wrap(obs, servo, text):
        nonlocal saved
        previous, saved = saved, None
        if (get_ident() != owner or servo.done or servo.env.steps != 0
                or follow.intent(text) != "bowl"):
            metrics["bypass"] += 1
            return original(obs, servo, text)

        preview = isinstance(servo, evaluate.Preview)
        signature = fingerprint(obs)
        if signature is None:
            return original(obs, servo, text)
        if (not preview and previous is not None and previous[0] is obs
                and previous[1] == signature and previous[2] == text):
            entries = previous[3]
            metrics["preview_consumed"] += 1
        else:
            entries = {}

        def intercept(name, geometry):
            def compute(frame):
                if (frame is not obs or servo.env.steps != 0
                        or get_ident() != owner or servo.done):
                    metrics["bypass_after_change"] += 1
                    return geometry(frame)
                if name not in entries:
                    entries[name] = geometry(frame)
                    metrics["computed_" + name] += 1
                else:
                    metrics["reused_" + name] += 1
                # Downstream skills may modify the returned arrays.
                return deepcopy(entries[name])
            return compute

        with ExitStack() as patches:
            for module, key in ((fixtures, "_scene"), (fixtures, "handles"), (bowls, "locate")):
                patches.enter_context(patch.object(module, key, intercept(key, getattr(module, key))))
            try:
                return original(obs, servo, text)
            except evaluate.Hover:
                if preview and servo.env.steps == 0 and fingerprint(obs) == signature:
                    saved = (obs, signature, text, entries)
                    metrics["preview_saved"] += 1
                raise

    try:
        with patch.object(fixtures, "drawer", wrap):
            yield
    finally:
        saved = None
        record["drawer_cache"] = dict(metrics)
