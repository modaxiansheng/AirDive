"""Start one simulation-only AirDive controller on a fresh RoboDojo reset."""
from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

from airdive.adapters import robodojo
from airdive.api import Observation

from .bridge import NativeBridge
from .occlusion import OcclusionPolicy


def run_cover(adapter, initial, planner, output, *, approach="auto", max_calls=112, timeout_s=520.):
    """The caller owns reset and close. planner(rgb, prompt, schema) returns a dictionary.

    Only a fresh RGB image, instruction and colour vocabulary go to the model.
    Set planner=None for a geometry-only control. Otherwise use a bounded planner.
    The session deadline is checked between commands, and cannot interrupt a blocked callback.
    """
    def factory(observe, record):
        return OcclusionPolicy(observe, planner, record, approach=approach)
    return _run(adapter, initial, output, factory, max_calls, timeout_s)


def run_swap(adapter, initial, output, *, max_calls=112, timeout_s=520.):
    """Swap two T-shaped blocks via a measured free patch. No image model is called."""
    from .swap import SwapPolicy

    return _run(adapter, initial, output, SwapPolicy, max_calls, timeout_s)


def run_exchange(adapter, initial, output, *, max_calls=112, timeout_s=520.):
    """Swap two blocks via an empty mat, confirming each placement with a stroke."""
    from .exchange import ExchangePolicy

    return _run(adapter, initial, output, ExchangePolicy, max_calls, timeout_s)


def _run(adapter, initial, output, factory, max_calls, timeout_s):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    bridge = NativeBridge(adapter)
    session = bridge.start(out / "native", max_calls=max_calls, timeout_s=timeout_s)

    def observe():
        obs = bridge.native_obs
        camera = robodojo._camera(obs["vision"]["cam_head"])
        return Observation(obs["instruction"], camera, adapter.proprio(), initial.table_z)

    def record(kind, **fields):
        event = dict(event=kind, steps=adapter.steps, elapsed=monotonic()-start, **fields)
        with (out / "events.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(event, allow_nan=False, default=lambda a: a.tolist()), file=stream)

    policy = factory(observe, record)
    try:
        summary = session.run(policy)
    except BaseException:
        session.toolkit.close()
        raise
    if summary["steps"] != adapter.steps or summary["success"] != adapter.result()["success"]:
        raise RuntimeError("Native action count or verdict mismatch")
    summary.update(native=adapter.result(), verified=policy.verified, stop=policy.reason,
                   elapsed_s=monotonic()-start)
    with (out / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, allow_nan=False, default=lambda a: a.tolist())
    return summary
