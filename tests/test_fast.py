from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from airdive.api import Arm, Target
from airdive_fast import evaluate as fast, source
from airdive_v2.evaluate import Clock
from airdive_v3 import compound, evaluate as v3
from scripts.motion_eval import Measured


class Scene:
    def __init__(self, height=1., limit=8):
        self.steps = 0
        self.max_steps = limit
        self.hand = Arm(np.array([0., 0., height]), 1.)
        self.targets = []

    def step(self, goal):
        self.targets.append(goal)
        self.hand.xyz += .01*(goal.xyz-self.hand.xyz)
        self.steps += 1
        return self.steps == self.max_steps

    def proprio(self):
        return {"right": self.hand}


def servo(**kwargs):
    return v3.Continuation(Scene(**kwargs), perf_counter(), [])


@pytest.mark.parametrize("xyz, hand", [
    ([.1, 0., .924], 1.), ([.1, 0., 1.], .924), ([1., 0., 1.], 1.),
    ([0., 0., np.nan], 1.), ([0., 0., 1.], 1.), ([0., 0.], 1.)])
def test_reject_unusable_sources_before_motion(xyz, hand):
    s = servo(height=hand)
    assert not fast.advance(s, .8, source.Approach(np.array(xyz), 0.))
    assert not s.log and not s.env.targets


@pytest.mark.parametrize("limit", [1, 2, 3, 5])
def test_short_prefix_cannot_close_or_skip_an_approved_waypoint(limit):
    s = servo(limit=limit)
    p = source.Approach(np.array([.2, .1, 1.]), .5)
    frames = []
    assert fast.advance(s, .8, p, lambda: frames.append(s.env.steps))
    assert frames == ([1] if limit > 1 else [])
    assert s.env.steps == min(limit, 3) == s.log[0]["steps"]
    assert s.pending is None and s.done == (limit <= 3)
    assert all(t.opening == 1. and t.arm == "right" for t in s.env.targets)
    assert s.log[0]["origin_xyz"] == [0., 0., 1.]
    assert np.linalg.norm(p.xyz - s.env.hand.xyz) < np.linalg.norm(p.xyz - s.log[0]["origin_xyz"])


def test_plate_uses_open_prefix_then_replans(monkeypatch):
    s = servo()
    monkeypatch.setattr(v3.SKILLS["bowls"], "handle", lambda *_: False)
    def plate(obs, probe, text):
        probe.move("right", np.array([.2, .1, 1.]), 0., .5, "flank plate")
        pytest.fail("preview passed a high waypoint")
    monkeypatch.setattr(v3.SKILLS["fixtures"], "handle", plate)
    assert fast.preposition(NS(table_z=.8), s, "push the plate") == "fixtures"
    assert s.pending is None and s.log[0]["opening"] == 1.


@pytest.mark.parametrize("tilted, change", [(False, None), (True, None), (False, "obs"),
                                           (False, "env"), (False, "camera")])
def test_early_view_is_timed_and_scoped(monkeypatch, tilted, change):
    s = servo()
    obs = NS(table_z=.8)
    for name in ("bowls", "fixtures"):
        monkeypatch.setattr(v3.SKILLS[name], "handle", lambda *_: False)
    monkeypatch.setattr(fast, "propose", lambda *_: source.Approach(
        np.array([.2, .1, 1.]), .5, .2 if tilted else 0.))
    monkeypatch.setattr(fast, "Tilt", lambda env, pitch: env)
    render = Mock(side_effect=lambda *a, **k: (s.env.steps, object()))
    monkeypatch.setattr(compound, "overhead", render)
    with fast.early_view():
        assert v3.preposition(obs, s, "mug") == "compound"
        assert render.call_count == 1
        e = object() if change == "env" else s.env
        o = object() if change == "obs" else obs
        kw = dict(width=100) if change == "camera" else {}
        stamp, _ = compound.overhead(e, o, **kw)
        assert stamp == (3 if change else 0 if tilted else 1)
        assert compound.overhead(s.env, obs)[0] == 3
        assert render.call_count == (3 if change else 2)
    assert compound.overhead is render


def test_context_restores_evaluator_and_never_replaces_clock():
    prior = v3.episode, v3.preposition, v3.fingerprint, compound.overhead
    with pytest.raises(RuntimeError):
        with fast.fast_policy():
            assert v3.Clock is Clock
            assert v3.fingerprint() == fast.fingerprint()
            raise RuntimeError
    assert prior == (v3.episode, v3.preposition, v3.fingerprint, compound.overhead)


def test_trajectory_monitor_checks_measured_arm_not_target():
    env = Scene()
    tracker = Measured(env, env.proprio())
    tracker.step(Target("right", np.array([.01, 0., 1.]), 1.))
    assert tracker.measurement is None
    tracker.step(Target("right", np.array([.25, 0., 1.]), 1.))
    assert tracker.measurement["arm"] == "right" and tracker.measurement["step"] == 2
    assert .001 <= tracker.measurement["displacement_m"] < .003


def test_pro_context_uses_same_short_approach_and_its_own_skill_hash():
    from airdive_transfer import fixtures
    from scripts import fast_pro, libero_inventory
    from pathlib import Path

    prior = v3.SKILLS, v3.fingerprint, v3.episode
    with fast_pro.policy():
        assert v3.SKILLS["fixtures"] is fixtures
        assert v3.fingerprint() == fast_pro.fingerprint() != fast.fingerprint()
        assert v3.Clock is Clock
    assert prior == (v3.SKILLS, v3.fingerprint, v3.episode)
    root = Path(__file__).resolve().parents[1]
    assert libero_inventory.jsonl(root/"configs/smoke/pro16.jsonl") == [
        j for j in libero_inventory.jobs("pro") if j["task"] == 0]
    assert libero_inventory.jsonl(root/"configs/smoke/base40.jsonl") == list(libero_inventory.jobs("base"))
