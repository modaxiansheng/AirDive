"""Unit checks for instruction-colour assignment, handoff and action stopping."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.planner import PlanningError, Stream
from scripts.dojo_blocks import stack_plan
from scripts.dojo_feedback import FeedbackView, measured, relay_site


def tabletop():
    rgb = np.full((300, 480, 3), 145, np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    k = np.array([[500., 0, 240], [0, 500., 150], [0, 0, 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    arms = {side: Arm(np.array([x, -.08, .86]), 1.) for side, x in
            (("left", -.30), ("right", .30))}
    return Observation("Stack the blocks from bottom to top in the order of red, "
                       "orange and green.", Camera(rgb, depth, k, pose), arms, .7)


def tiles(obs, hues):
    for x, hue in zip((114, 220, 353), hues):
        region = np.s_[104:125, x-10:x+11]
        obs.camera.depth[region] = .96
        hsv = np.uint8([[[hue, 210, 224]]])
        obs.camera.rgb[region] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]


def test_context_resolves_boundary_but_rejects_duplicate_and_out_of_palette():
    obs = tabletop()
    tiles(obs, (179, 23, 60))
    assert stack_plan(obs, []) is None
    plan = stack_plan(obs, [], contextual=True)
    assert plan.source[0] < 458 < plan.source[2]
    assert plan.destination[0] < 238 < plan.destination[2]
    tiles(obs, (0, 0, 60))
    assert stack_plan(obs, [], contextual=True) is None
    tiles(obs, (0, 110, 60))
    assert stack_plan(obs, [], contextual=True) is None


def test_relay_needs_a_real_clear_table_patch_and_two_reach_regions():
    obs = tabletop()
    rest = {name: a.xyz for name, a in obs.arms.items()}
    a, b = np.array([.23, -.07]), np.array([-.21, -.13])
    site = relay_site(obs, rest, "right", a, b)
    assert -.07 < site[0] < 0
    assert relay_site(obs, rest, "right", a, a) is None
    obs.camera.depth[:, 180:285] = .94
    assert relay_site(obs, rest, "right", a, b) is None
    obs.camera.depth[:, 180:285] = np.nan
    assert relay_site(obs, rest, "right", a, b) is None


def test_partial_stack_defers_when_support_is_hidden():
    obs = tabletop()
    view = FeedbackView(None, obs, Mock())
    view.placements = 1
    with pytest.raises(PlanningError, match="support"):
        view.predict(None, obs.instruction, ["released"], Stream())
    view.model.predict.assert_not_called()


class TestClock:
    steps = 0
    max_steps = 350

    def test_press_stops_after_one_full_sequence(self):
        self.obs = tabletop()
        self.obs.instruction = "Press the blue button."
        cv2.circle(self.obs.camera.depth, (130, 150), 15, .964, -1)
        cv2.circle(self.obs.camera.rgb, (130, 150), 15, (35, 49, 236), -1)
        self.home = Mock()
        self.observe = Mock(return_value=self.obs)
        policy = Mock()
        data = measured(self, self.obs, policy, max_plans=4)
        assert data["feedback"] == [{"counts": [1]}]
        assert len(data["plans"]) == 1 and data["first_motion_ms"] > 0
        assert sum(m["steps"] for m in data["moves"]) == self.steps
        self.home.assert_called_once()
        self.observe.assert_not_called()
        policy.predict.assert_not_called()

    def proprio(self):
        return self.obs.arms

    def step(self, target):
        self.steps += 1
        self.obs.arms[target.arm] = Arm(target.xyz.copy(), target.opening)
        return self.steps >= self.max_steps

    def result(self):
        return {"success": False, "score": 0}
