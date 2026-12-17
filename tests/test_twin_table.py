"""Synthetic RGB-D, observation-only fake arms and unmodified verdicts."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.language import roles
from airdive.planner import Plan, PlanningError
from scripts import twin_table as tt


def view(text):
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth = np.ones(rgb.shape[:2])
    K = np.array([[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.74
    arms = {arm: Arm(np.array([x, -.19, .95]), 1.)
            for arm, x in (("left", -.30), ("right", .30))}
    return Observation(text, Camera(rgb, depth, K, T), arms, .74)


class Fake:
    def __init__(self, obs, closed=.42):
        self.arms = dict(obs.arms)
        self.steps, self.max_steps = 0, 100
        self.closed = closed

    def proprio(self):
        return self.arms

    def step(self, cmd):
        self.steps += 1
        self.arms[cmd.arm] = Arm(cmd.xyz, cmd.opening or self.closed)
        return self.steps == self.max_steps

    def result(self):
        return {"success": False}


class Planner:
    def __init__(self, plan=None):
        self.plan = plan
        self.calls = 0

    def predict(self, rgb, query, history, trace, *args):
        self.calls += 1
        trace.model = "test"
        if self.plan is None:
            raise PlanningError("no parsed box")
        return self.plan


@pytest.mark.parametrize("text,source,receiver", [
    ("Click the alarm clock's center of the top side button", "clock", None),
    ("Use an arm to click the switch.", "switch", None),
    ("Place the empty cup on the coaster.", "cup", "coaster"),
    ("Grab the mouse and place it on a colored mat", "mouse", "mat"),
    ("Put the phone on its stand", "phone", "stand"),
    ("Weigh an object on the scale", "object", "scale"),
    ("Place the container on the plate", "container", "plate"),
    ("Pick a can and move it beside the pot", "can", "pot"),
    ("Move the pillbottle onto the pad", "bottle", "pad"),
    ("Move the stapler to a colored mat", "stapler", "mat"),
    ("Stack the green block on the red block", "red", "green"),
    ("Put the shoe on a mat", "shoe", "mat"),
    ("Put the can into the basket and lift the basket", "can", "basket"),
])
def test_text_selects_groundable_roles(text, source, receiver):
    task = tt.intent(text)
    assert (task.source, task.receiver) == (source, receiver)
    assert len(roles(task.query)[1]) == (2 if receiver else 1)


def check_record(record, planner):
    assert planner.calls == 1
    assert record["result"] == {"success": False}
    assert sum(m["steps"] for m in record["moves"]) == record["steps"]
    for key, module in (("controller_sha", tt), ("base_controller_sha", tt.twin),
                        ("measurement_sha", tt.twin.motion_eval)):
        assert record[key] == sha256(Path(module.__file__).read_bytes()).hexdigest()
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("height", [.006, 0.])
def test_thin_colored_mat_is_distinct_even_when_boxes_repeat(height):
    obs = view("Grab the mouse and place it on the mat")
    obs.camera.depth[100:126, 76:119] = .962
    obs.camera.depth[68:138, 184:269] = 1.-height
    obs.camera.rgb[68:138, 184:269] = [10, 40, 178]
    box = (230, 400, 375, 550)
    planner = Planner(Plan("pick", box, box))
    record = tt.rollout(Fake(obs), obs, planner, max_plans=1)
    check_record(record, planner)
    assert record["plans"][0]["source_xy"][0] < 0 < record["plans"][0]["receiver_xy"][0]
    assert record["motion"]["displacement_m"] >= .001
    assert any(m["phase"] == "release" for m in record["moves"])


def test_block_colors_determine_two_grasps_when_language_box_is_missing():
    obs = view("Stack the green block on the red block")
    for x, color in ((102, [192, 23, 30]), (214, [20, 163, 43])):
        obs.camera.depth[128:148, x:x+20] = .95
        obs.camera.rgb[128:148, x:x+20] = color
    planner = Planner()
    record = tt.rollout(Fake(obs), obs, planner, max_plans=1)
    check_record(record, planner)
    arms = [m["arm"] for m in record["moves"] if m["phase"] == "grasp"]
    assert arms == ["left", "right"]
    placements = [m["xyz"] for m in record["moves"] if m["phase"] == "place"]
    np.testing.assert_allclose(placements[0][:2], placements[1][:2])
    assert placements[1][2] > placements[0][2]


def test_empty_lift_does_not_transport():
    obs = view("Move the pill bottle to the pad")
    obs.camera.depth[108:130, 84:104] = .909
    obs.camera.depth[82:144, 175:244] = .993
    planner = Planner()
    record = tt.rollout(Fake(obs, 0.), obs, planner, max_plans=1)
    check_record(record, planner)
    assert record["plans"][0]["rejected"] == "empty lift"
    assert not any(m["phase"] == "transport" for m in record["moves"])


@pytest.mark.parametrize("text", ["Click the bell", "Press the switch", "Press the alarm clock"])
def test_press_and_legacy_paths_keep_all_three_hashes(text):
    obs = view(text)
    obs.camera.depth[100:140, 72:113] = .948
    planner = Planner()
    record = tt.rollout(Fake(obs), obs, planner, max_plans=1)
    check_record(record, planner)
    assert any(m["phase"] == "press" for m in record["moves"])


def test_unrecognized_language_uses_original_planner_with_provenance():
    obs = view("Raise the toy")
    planner = Planner()
    record = tt.rollout(Fake(obs), obs, planner, max_plans=1)
    check_record(record, planner)
