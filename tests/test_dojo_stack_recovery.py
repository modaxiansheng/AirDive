"""Synthetic, calibrated tabletop scenes. No simulator or model is required."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from airdive.api import Camera, Observation
from airdive.planner import PlanningError, Stream
from scripts import dojo_feedback
from scripts import dojo_stack_recovery as stack


def scene(tops, instruction="Please stack the three blocks with different textures."):
    depth = np.ones((160, 240), np.float32)
    for x, height in tops:
        depth[70:91, x-10:x+11] = 1.0 - height
    rgb = np.full((*depth.shape, 3), 140, np.uint8)
    k = np.array([[500., 0., 120.], [0., 500., 80.], [0., 0., 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    return Observation(instruction, Camera(rgb, depth, k, pose), {}, .7)


def first_frame():
    return scene([(40, .04), (100, .04), (190, .04)])


def first_reference():
    report = {}
    plan = stack.proposal(first_frame(), [], report)
    assert plan.action == "pick"
    base, pending = stack.anchor(report)
    assert report["source"]["xy"][0] < base["xy"][0] < pending["xy"][0]
    return base, pending


def ordered_faces(obs):
    return sorted(stack.faces(obs), key=lambda face: face["height"])


def test_consensus_rejects_ambiguous_and_ordered_requests():
    obs = scene([(40, .04), (90, .04), (140, .04), (190, .04)])
    report = {}
    assert stack.proposal(obs, [], report) is None
    assert report["reason"] == "ambiguous"
    assert stack.anchor(report) is None
    assert stack.requested("  Stack 3 CUBES! ")
    assert not stack.requested("Stack three cubes from red to green.")
    assert not stack.requested("Stack the three blocks from bottom to top.")


def test_recheck_remaining_face_needs_current_depth():
    memory = first_reference()
    obs = scene([(99, .08), (190, .04)])
    _, tower = ordered_faces(obs)
    route = dict(reason="candidate_count", faces=[tower])
    plan = stack.resume_stack(obs, route, memory)
    assert route["reason"] == "verified_remaining"
    assert stack.contact_matches(obs, plan, route)
    obs.camera.depth[70:91, 180:201] = np.nan
    assert stack.refit(obs, memory[1]) is None
    assert stack.resume_stack(obs, dict(reason="candidate_count", faces=[tower]), memory) is None


def test_handoff_requires_unique_support_and_source():
    memory = first_reference()
    obs = scene([(99, .08), (165, .04)])
    handoff, tower = ordered_faces(obs)
    site = handoff["xy"]
    for faces in ([], [handoff], [tower, tower], [handoff, handoff, tower]):
        assert stack.resume_stack(obs, dict(reason="ambiguous", faces=faces), memory, site) is None
    route = dict(reason="ambiguous", faces=[handoff, tower])
    plan = stack.resume_stack(obs, route, memory, site, local_handoff=False)
    assert plan.source == handoff["box"]
    assert route["reason"] == "verified_handoff"
    assert "local_handoff" not in route


def test_local_handoff_reprojects_the_observed_square():
    memory = first_reference()
    obs = scene([(99, .08), (165, .04)])
    handoff, tower = ordered_faces(obs)
    site = handoff["xy"]
    route = dict(reason="candidate_count", faces=[tower])
    assert stack.resume_stack(obs, route, memory, site, local_handoff=False) is None
    plan = stack.resume_stack(obs, route, memory, site)
    assert route["local_handoff"] and route["previous"] == "candidate_count"
    assert stack.contact_matches(obs, plan, route)
    assert plan.source[0] < 1000 * 165 / 240 < plan.source[2]
    obs.camera.depth[80, 165] = .9
    assert stack.landing_face(obs, site, .04) is None


@pytest.mark.parametrize("site", [[np.nan, 0], [0], [2., .4], [0., 0.]])
def test_invalid_or_empty_handoff(site):
    assert stack.landing_face(scene([]), site, .04) is None


def predict(view, history, callback=None):
    obs = view.obs
    return view.predict(obs.camera.rgb, obs.instruction, history, Stream(), callback)


@pytest.mark.parametrize("memory", [False, True])
def test_memory_is_local_to_one_episode(monkeypatch, memory):
    monkeypatch.setattr(stack.dojo_blocks, "stack_plan", lambda *a, **kw: None)
    fallback = Mock()
    view = stack.StackRecoveryView(None, first_frame(), fallback, memory=memory)
    ready = Mock()
    initial = predict(view, [], ready)
    ready.assert_called_once_with("pick", initial.source)
    assert (view.reference is not None) == memory
    assert stack.StackRecoveryView(None, view.obs, fallback).reference is None
    view.obs = scene([(99, .08), (190, .04)])
    _, tower = ordered_faces(view.obs)
    monkeypatch.setattr(stack, "faces", lambda obs: iter([tower]))
    view.placements = 1
    result = predict(view, ["released"])
    if memory:
        assert result.destination == tower["box"]
        fallback.predict.assert_not_called()
    else:
        assert result is fallback.predict.return_value
    json.dumps(view.decisions, allow_nan=False)


def test_delayed_handoff_never_reuses_a_stale_source(monkeypatch):
    monkeypatch.setattr(stack.dojo_blocks, "stack_plan", lambda *a, **kw: None)
    view = stack.StackRecoveryView(None, first_frame(), Mock())
    predict(view, [])
    view.obs = scene([(99, .08), (190, .04)])
    _, tower = ordered_faces(view.obs)
    monkeypatch.setattr(stack, "faces", lambda obs: iter([tower]))
    view.placements = 1
    view.relayed = True
    view.events.append({})
    assert predict(view, ["released"]) is view.model.predict.return_value
    assert not view.block_plan


def test_contact_rejection_falls_back_without_arming_memory(monkeypatch):
    monkeypatch.setattr(stack.dojo_blocks, "stack_plan", lambda *a, **kw: None)
    monkeypatch.setattr(stack.dojo_adaptive, "pinch", Mock(side_effect=PlanningError("occluded")))
    view = stack.StackRecoveryView(None, first_frame(), Mock())
    assert predict(view, []) is view.model.predict.return_value
    assert view.decisions[0]["reason"] == "contact_rejected"
    assert view.reference is None and not view.block_plan


def test_original_feedback_has_priority(monkeypatch):
    view = stack.StackRecoveryView(None, first_frame(), Mock())
    monkeypatch.setattr(stack.dojo_blocks, "stack_plan", Mock(return_value=Mock()))
    original = Mock()
    monkeypatch.setattr(dojo_feedback.FeedbackView, "predict", original)
    assert predict(view, []) is original.return_value
    assert view.decisions[0]["reason"] == "preserve_original"


def test_variants_have_distinct_receipts_and_the_default_is_unchanged(monkeypatch):
    prior_servo = stack.control.Servo
    monkeypatch.setattr(stack.control, "rollout", lambda *a, **kw: {})
    runs = [stack.measured(None, first_frame(), None, **options)
            for options in ({}, {"memory": False}, {"local_handoff": False})]
    assert len({r["controller_sha"] for r in runs}) == 3
    assert all(r["first_motion_ms"] is None for r in runs)
    assert all(r["stack_recovery"]["feedback_sha"] == dojo_feedback.controller_hash() for r in runs)
    assert stack.control.Servo is prior_servo


def test_cli_forwards_options_and_restores_default(monkeypatch):
    original = dojo_feedback.measured

    def fake_main(argv):
        assert argv == ["--mode", "serial"]
        return dojo_feedback.measured.keywords

    monkeypatch.setattr(dojo_feedback, "main", fake_main)
    opts = stack.main(["--mode", "serial", "--no-local-handoff"])
    assert opts == {"memory": True, "local_handoff": False}
    assert dojo_feedback.measured is original


@pytest.mark.parametrize("memory, local, recovered", [
    (True, True, True), (True, False, False), (False, True, False),
])
def test_handoff_recovery_switches_on_the_same_scene(monkeypatch, memory, local, recovered):
    monkeypatch.setattr(stack.dojo_blocks, "stack_plan", lambda *a, **kw: None)
    view = stack.StackRecoveryView(None, first_frame(), Mock(), memory=memory, local_handoff=local)
    predict(view, [])
    view.obs = scene([(99, .08), (165, .04)])
    handoff, tower = ordered_faces(view.obs)
    view.placements = 1
    view.relayed = True
    view.events.append({"site": handoff["xy"]})
    # Simulate a missed global detection while preserving the actual depth crop.
    monkeypatch.setattr(stack, "faces", lambda obs: iter([tower]))
    plan = predict(view, ["release", "handoff"])
    if recovered:
        assert plan.destination == tower["box"]
        assert view.decisions[-1]["local_handoff"]
        view.model.predict.assert_not_called()
    else:
        assert plan is view.model.predict.return_value
        assert not view.block_plan
