"""Frozen CPU kitchen controller. Language-only routing, one planning call per reset."""
from hashlib import sha256
from pathlib import Path
import os
import re
from unittest.mock import patch

from airdive import control
from airdive.planner import PlanningError
from scripts import kitchen_fixture as fixture
from scripts import kitchen_surface as surface

_surface_rollout = surface.rollout


def route(text):
    target = fixture.intent(text)
    if target and (target[0] == "rack" or re.match(r"^\s*(?:please )?(press|push|tap)\b", text, re.I)):
        return "fixture"
    try:
        operation, _ = surface.feedback.prior.parse(text)
    except PlanningError:
        return "general"
    # Source mentions and cleaning an appliance are not deposits.
    if operation == "deposit" and not re.search(
            r"\b(?:into|in|to)\s+(?:a\s+|the\s+)?(?:kitchen\s+)?sink\b", text, re.I):
        return "general"
    return "feedback"


def rollout(env, obs, planner, mode, max_plans):
    name = route(obs.instruction)
    fn = {"fixture": fixture.rollout, "feedback": _surface_rollout, "general": control.rollout}[name]
    record = fn(env, obs, planner, mode, max_plans)
    record.update(route=name)
    record.setdefault("auxiliary_rgbd", False)
    return record


def fingerprint():
    return sha256(bytes.fromhex(fixture.fingerprint()) + Path(__file__).read_bytes()).hexdigest()


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or len(os.sched_getaffinity(0)) > 4:
        raise RuntimeError("Expected CPU-only evaluation on up to four cores")
    with patch.object(surface, "rollout", rollout), patch.object(surface, "fingerprint", fingerprint):
        surface.main()


if __name__ == "__main__":
    main()
