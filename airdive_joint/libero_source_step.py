"""One visual, open-gripper prefix tick before full transfer verification."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import re

import numpy as np

from airdive.api import Target
from airdive.planner import PlanningError
from airdive_v2.servo import Tilt
from airdive_fast import source
from . import libero_overlap as original, libero_snapshot as snapshot


def proposed(obs, text):
    """Restrict the early step to a unique language route and supported source."""
    if [name for name in original.evaluate.SKILLS if original._language(name, text)] != ["compound"]:
        return None
    words = set(re.findall(r"[a-z]+", text.lower()))
    if not (("mug" in words and ("plate" in words or {"microwave", "close"} <= words))
            or {"moka", "stove"} <= words):
        return None
    try:
        if {"mug", "microwave", "close", "yellow"} <= words:
            rims = source.compound._rims(obs)
            if not rims:
                return None
            mug = max(rims, key=source.compound._yellow)
            handle = mug.points[:, 1].min()
            if mug.xy[1]-handle < mug.size[1]/2+.012:
                return None
            # Follow the original skill's floating-point operation order.
            grasp = np.r_[mug.xy[0], handle+.01, obs.table_z+.059]
            p = source.Approach(grasp+[0., -.06, .11], np.pi/2, 1.25)
        else:
            p = source.propose(obs, text)
        pos = obs.arms["right"].xyz
        if p is None or not p.eligible(obs.table_z, pos):
            return None
        points = original._foreground(obs)
        if (np.count_nonzero(np.sum((points-p.xyz[:2])**2, axis=1) < .074**2) < 9
                or np.linalg.norm(pos-p.xyz) < .04):
            return None
    except (PlanningError, np.linalg.LinAlgError):
        return None
    return p


def start(servo, p, record):
    """One native action toward a supported elevated source, never a grasp."""
    env = servo.env
    before = env.steps
    if before or servo.done or env.max_steps < 2:
        return
    start = env.proprio()["right"].xyz.copy()
    target = Target("right", p.xyz.copy(), 1., float(p.yaw))
    actuator = Tilt(env, p.pitch) if p.pitch else env
    entry = dict(phase="visual approach", arm="right", xyz=p.xyz.tolist(),
                 opening=1., yaw=float(p.yaw), pitch=float(p.pitch), at_step=before,
                 start_ms=(perf_counter()-servo.start)*1000)
    servo.log.append(entry)
    servo.done = actuator.step(target)
    if env.steps != before + 1:
        raise RuntimeError("invalid native prefix step")
    state = env.proprio()["right"]
    distance = float(np.linalg.norm(state.xyz - p.xyz))
    entry.update(steps=1, error_m=distance, actual=state.xyz.tolist(),
                 aperture=float(state.opening), end_ms=(perf_counter()-servo.start)*1000)
    delta = float(np.linalg.norm(start-p.xyz)) - distance
    record.update(step=True, distance_gain_m=delta, first_step_m=float(np.linalg.norm(state.xyz-start)),
                  exact=False, origin_xyz=start.tolist())
    servo.prefix = p


@contextmanager
def early():
    current = None
    assess = original.assess
    info = {"step":False}

    class Continue(original.evaluate.Continuation):
        prefix = None

        def __init__(self, *args, **kwargs):
            nonlocal current
            super().__init__(*args, **kwargs)
            current = self

        def move(self, arm, xyz, opening, yaw, phase, **kw):
            p, self.prefix = self.prefix, None
            if p is not None and self.env.steps == 1:
                same = (arm == "right" and opening == 1. and yaw == p.yaw and
                        kw.get("pitch", 0.) == p.pitch and np.array_equal(xyz, p.xyz))
                info["exact"] = bool(same)
                if same:
                    kw["dwell"] = max(0, kw.get("dwell", 0)-1)
                    kw["limit"] = max(0, kw.get("limit", 36)-1)
                    if (not kw["limit"] or
                        (kw["dwell"] == 0 and self.log[-1]["error_m"] <= kw.get("tolerance", .008))):
                        return
            return super().move(arm, xyz, opening, yaw, phase, **kw)

    def check(obs, env, text):
        if current is not None and current.env is env and env.steps == 0:
            p = proposed(obs, text)
            if p is not None:
                start(current, p, info)
                if current.done:
                    return None, {"extra_view":False}
        return assess(obs, env, text)

    with patch.object(original.evaluate, "Continuation", Continue), patch.object(original, "assess", check):
        yield info


def episode(job, planner, pace, *, registry, dispatch):
    if registry != "transfer" or dispatch != "overlap":
        raise ValueError("transfer + overlap only")
    with snapshot.reuse() as frame, early() as metric:
        row = snapshot._episode(job, planner, pace, registry=registry, dispatch=dispatch)
        row.update(source_prefix=metric, same_step_reuse=frame.hits)
        return row


def fingerprint(*args, **kwargs):
    h = sha256(bytes.fromhex(snapshot.fingerprint(*args, **kwargs)))
    for path in (Path(source.__file__), Path(__file__)):
        h.update(path.name.encode()+b"\0"+path.read_bytes())
    return h.hexdigest()
