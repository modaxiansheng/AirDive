"""Observation-only checks of referring expressions and multiple transfers."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.planner import Plan, PlanningError
from scripts import twin_recovery as tr


CHAIN = "Build a stack at the center. Put the blue block on yellow and the red block on blue."


def view(text):
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.ones((240, 320))
    K = np.array([[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.74
    arms = {name: Arm(np.array([x, -.19, .95]), 1.)
            for name, x in (("left", -.30), ("right", .30))}
    return Observation(text, Camera(rgb, depth, K, T), arms, .74)


def cube(obs, x, colour, height=.045):
    area = np.s_[116:135, x-9:x+10]
    obs.camera.depth[area] = 1. - height
    obs.camera.rgb[area] = colour


def bowl_view(xs):
    obs = view("Stack three bowls on top of each other")
    y, x = np.indices(obs.camera.depth.shape)
    for cx in xs:
        radius = np.hypot(x-cx, y-135)
        obs.camera.depth[radius < 30] = .985
        obs.camera.depth[(radius < 30) & (radius > 27)] = .94
    return obs


class Env:
    def __init__(self, first, second=None, budget=100, opening=.48):
        self.arms = dict(first.arms)
        self.steps, self.max_steps = 0, budget
        self.opening, self.next = opening, second

    def proprio(self):
        return self.arms

    def observe(self):
        assert self.next is not None
        return self.next

    def step(self, cmd):
        assert self.steps < self.max_steps
        self.steps += 1
        self.arms[cmd.arm] = Arm(cmd.xyz, cmd.opening or self.opening)
        return self.steps >= self.max_steps

    def result(self):
        return dict(success=False)


class Model:
    def __init__(self, plan=None):
        self.calls = []
        self.plan = plan

    def predict(self, rgb, query, history, trace, *_):
        self.calls.append(query)
        trace.model = "test"
        if self.plan is None:
            raise PlanningError("no parsed box")
        return self.plan


@pytest.mark.parametrize("text", [
    "Use one arm to grasp the microphone and handover it to the other arm",
    "Pick up two shoes and put them into a shoebox",
    "Use both arms to put the phone on a stand",
    "Build a three-block stack",
])
def test_unresolved_multi_object_language_does_not_trigger_single_transfer(text):
    assert tr.intent(text) is None


def test_distinguishes_object_and_phone_placement():
    assert tr.intent("Put the phone on the stand").source == "phone"
    assert tr.intent("Place the object on a stand").source == "object"
    assert tr.intent("Place the can in a basket").source == "can"
    assert tr.intent("Place every bread into the basket").receiver == "basket"


def test_order_comes_from_dependencies_even_if_phrases_are_reversed():
    assert tr.block_order(CHAIN) == ("yellow", "blue", "red")
    assert tr.block_order("Stack red on blue then green on yellow then blue on green") == (
        "yellow", "green", "blue", "red")
    assert not tr.block_order("Stack red on blue and blue on red")
    assert not tr.block_order("Stack red on blue and yellow on blue")


def test_two_views_build_a_stack_using_only_visible_height_as_progress():
    obs, new = view(CHAIN), view(CHAIN)
    cube(obs, 64, [210, 208, 29])
    cube(obs, 111, [25, 15, 215])
    cube(obs, 260, [219, 20, 10])
    cube(new, 162, [25, 15, 215], .09)
    cube(new, 260, [219, 20, 10])
    model = Model()
    result = tr.policy(Env(obs, new), obs, model)
    assert [c["level"] for c in result["plans"]] == [0, 1]
    assert [c.split()[2] for c in model.calls] == ["blue", "red"]
    placed = [m for m in result["moves"] if m["phase"] == "place"]
    assert len(placed) == 3
    assert placed[0]["xyz"][2] < placed[1]["xyz"][2] < placed[2]["xyz"][2]
    assert placed[-1]["xyz"][0] == pytest.approx(.00455, abs=.003)
    assert result["result"] == {"success": False}
    assert result["recovery_sha"] == sha256(Path(tr.__file__).read_bytes()).hexdigest()
    assert sum(m["steps"] for m in result["moves"]) == result["steps"]
    json.dumps(result, allow_nan=False)
    # A predicted or remembered release without a double-height support
    # cannot make the next placement valid.
    new.camera.depth[new.camera.depth < .95] = .955
    with pytest.raises(PlanningError, match="height-verified"):
        tr.next_blocks(new, tr.block_order(CHAIN))


def test_bowl_support_is_central_then_observed_again():
    obs = bowl_view((54, 177, 267))
    support, source = tr.bowls(obs)
    assert support.xy[0] == pytest.approx(.04, abs=.01)
    assert source.xy[0] > support.xy[0]
    second = bowl_view((54, 176))
    result = tr.policy(Env(obs, second), obs, Model())
    assert sum(m["phase"] == "place" for m in result["moves"]) == 2
    assert all(abs(p["receiver_xy"][0] - .04) < .01 for p in result["plans"])
    with pytest.raises(PlanningError, match="support"):
        tr.bowls(bowl_view((54, 267)), support.xy)


@pytest.mark.parametrize("mode", ["stream", "serial"])
def test_object_stand_uses_observed_height_and_preserves_native_stop(mode):
    obs = view("Use one arm to place the object on the stand")
    obs.camera.depth[100:133, 70:94] = .936
    obs.camera.depth[73:132, 205:242] = .924
    model = Model(Plan("pick", (217, 415, 295, 555), (640, 306, 760, 550)))
    result = tr.policy(Env(obs), obs, model, mode, 1)
    place = next(m for m in result["moves"] if m["phase"] == "place")
    assert place["xyz"][0] > 0 and place["xyz"][2] > obs.table_z+.076
    assert result["recovery_route"] == "object:stand"
    stopped = tr.policy(Env(obs, budget=2), obs, model, mode, 1)
    assert stopped["steps"] == 2
    assert not any(m["phase"] == "place" for m in stopped["moves"])


def test_two_arm_basket_carry_and_empty_grasp():
    obs = view("Place the object inside the basket and use the other arm to move the basket away")
    obs.camera.depth[100:133, 70:94] = .936
    obs.camera.depth[73:166, 190:275] = .902
    obs.camera.depth[112:124, 190:275] = .851
    result = tr.policy(Env(obs), obs, Model(), max_plans=1)
    assert [m["arm"] for m in result["moves"] if m["phase"] == "grasp"] == ["left", "right"]
    assert result["moves"][-1]["phase"] == "carry"
    empty = tr.policy(Env(obs, opening=0.), obs, Model(), max_plans=1)
    assert empty["plans"][0]["rejected"] == "empty lift"
    assert not any(m["phase"] == "transport" for m in empty["moves"])
