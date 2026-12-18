"""Synthetic RGB-D observations with real preview and skill implementations."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive_joint.frame_reuse import cached_drawer
from airdive_joint.runner import policy
from airdive_transfer import fixtures as transfer
from airdive_v3 import evaluate, fixtures
from scripts.joint_libero import roster


def drawer_frame():
    y, x = np.indices((384, 384))
    rgb = np.zeros((384, 384, 3), np.uint8)
    depth = np.ones((384, 384))
    intrinsics = np.array([[384., 0., 191.5], [0., 384., 191.5], [0., 0., 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = 1.
    for height in (.054, .122, .19):
        row = round(191.5 + 384 * .26 / (1 - height))
        strip = np.s_[row - 2:row + 3, 174:210]
        rgb[strip] = [99, 99, 99]
        depth[strip] = 1 - height - .004 * (row - y[strip])
    rim = abs(np.hypot(x - 113, y - 150) * .935 / 384 - .052) < .0018
    depth[rim], rgb[rim] = .935, (170, 170, 75)
    return Observation("open the top drawer and put the bowl inside",
                       Camera(rgb, depth, intrinsics, transform),
                       {"right": Arm(np.array([-.13, 0., .32]), 1.)}, 0.)


class StopAtMove:
    done = False

    def __init__(self, env):
        self.env, self.log = env, []

    def move(self, *args, **kwargs):
        self.action = (args[0], args[1].tolist(), *args[2:], kwargs)
        raise evaluate.Hover


def preview_and_move(mode):
    obs = drawer_frame()
    env = SimpleNamespace(steps=0, proprio=lambda: obs.arms)
    record = dict(checkpoint={}, events=[])
    trial, second = StopAtMove(env), StopAtMove(env)
    prior = fixtures.drawer
    with policy(mode, record):
        for servo in (evaluate.Preview(env), trial, second):
            with pytest.raises(evaluate.Hover):
                transfer.handle(obs, servo, obs.instruction)
    assert fixtures.drawer is prior
    assert trial.action == second.action
    return trial.action, record


def test_skill_keeps_waypoint_and_consumes_preview_once():
    assert roster("reuse", "base200", 0) == roster("joint", "base200", 0)
    expected, old = preview_and_move("joint")
    actual, record = preview_and_move("reuse")
    assert actual == expected
    assert "drawer_cache" not in old
    assert record["drawer_cache"]["preview_consumed"] == 1
    assert record["drawer_cache"]["computed_handles"] == 2


@pytest.mark.parametrize("change", ["nothing", "clone", "rgb", "depth", "K", "T", "hand",
                                     "opening", "instruction", "table", "step", "done"])
def test_immutable_preview_and_invalidation(change):
    obs = drawer_frame()
    text = obs.instruction
    env = SimpleNamespace(steps=0, proprio=lambda: obs.arms)
    record = {}

    def handle(frame, servo, instruction):
        result = fixtures.handles(frame)
        assert result[0] == 7
        result[0] = 9
        if isinstance(servo, evaluate.Preview):
            raise evaluate.Hover
        return True

    with patch.object(fixtures, "handles", side_effect=lambda _: np.array([7])) as search, \
            patch.object(fixtures, "drawer", handle), cached_drawer(record):
        with pytest.raises(evaluate.Hover):
            fixtures.drawer(obs, evaluate.Preview(env), text)
        real = StopAtMove(env)
        if change == "clone":
            obs = deepcopy(obs)
        elif change in ("rgb", "depth", "K", "T"):
            getattr(obs.camera, change).flat[0] += 1
        elif change == "hand":
            obs.arms["right"].xyz[0] += .001
        elif change == "opening":
            obs.arms["right"].opening = 0.
        elif change == "table":
            obs.table_z += .001
        elif change == "instruction":
            obs.instruction = text.upper()
        elif change == "step":
            env.steps = 1
        elif change == "done":
            real.done = True
        assert fixtures.drawer(obs, real, text)
        assert search.call_count == (1 if change == "nothing" else 2)
    assert record["drawer_cache"].get("preview_consumed", 0) == int(change == "nothing")


def test_combined_dispatch_restores_both_patches():
    from airdive_joint.runner import snapshot
    from airdive_joint.physical import check_reuse

    original = snapshot._episode
    with policy("reuse-ready", dict(events=[], checkpoint={})):
        assert snapshot._episode.func is original
        assert snapshot._episode.keywords == {"ready_only": True}
    assert snapshot._episode is original
    assert roster("reuse-ready", "base200", 2) == roster("joint", "base200", 2)
    actual, row = preview_and_move("reuse-ready")
    assert actual == preview_and_move("joint")[0]
    check_reuse(dict(row, mode="reuse-ready", ready_only=True))
    with pytest.raises(ValueError, match="dispatch-mode"):
        check_reuse(dict(row, mode="reuse-ready", ready_only=False))


@pytest.mark.parametrize("counters", [None, {"preview_consumed": 1},
                                      {"preview_saved": 2, "preview_consumed": 2},
                                      {"bypass": -1}, {"bypass": True}, {"unverified": 4}])
def test_reuse_receipts_reject_bad_counters(counters):
    from airdive_joint.physical import check_reuse

    with pytest.raises(ValueError):
        check_reuse(dict(mode="reuse", ready_only=False, drawer_cache=counters))
