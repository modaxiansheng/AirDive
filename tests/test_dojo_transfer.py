from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from airdive.api import Arm
from airdive.geometry import Contact
from airdive.planner import Plan, PlanningError
from scripts import dojo_transfer as transfer


class Scene:
    steps, max_steps = 0, 120
    block_plan = relayed = False
    buttons = ()
    deposit = align_plan = None

    def __init__(self, aperture):
        self.events = []
        self.rest = {"left": np.array([-.3, 0., .83]), "right": np.array([.3, 0., .83])}
        self.hands = {k: Arm(v.copy(), 1.) for k, v in self.rest.items()}
        self.aperture = aperture

    def proprio(self):
        return self.hands

    def step(self, goal):
        self.steps += 1
        self.hands[goal.arm] = Arm(goal.xyz.copy(), max(self.aperture, goal.opening))
        return self.steps >= self.max_steps


def test_two_endpoint_reach_can_differ_from_source_nearest():
    rest = Scene(.2).rest
    assert transfer.route(rest, [-.035, .01], [.24, .02]) == "right"
    assert transfer.route(rest, [-.22, .04], [.02, .02]) == "left"
    with pytest.raises(PlanningError):
        transfer.route(rest, [0., 0.], [np.nan, .1])


@pytest.mark.parametrize("aperture", [0., .02, .27, 1.])
def test_only_transport_a_confirmed_grasp(aperture):
    env = Scene(aperture)
    log = []
    servo = transfer.TransferServo(env, perf_counter(), log)
    obs = SimpleNamespace(table_z=.70)
    plan = Plan("pick", (20, 20, 40, 40), (150, 70, 180, 110))
    c = Contact(np.array([-.04, .02, .72]), .74, 0., .035)
    with patch.object(transfer.dojo_adaptive, "pinch", return_value=c):
        assert servo.approach(obs, "pick", plan.source) is c
        assert not log
    with patch.object(transfer, "destination", return_value=np.array([.18, .02, .71])):
        if aperture == .27:
            servo.finish(obs, plan, c)
            assert any(m["phase"] == "release" for m in log)
        else:
            with pytest.raises(PlanningError, match="unconfirmed"):
                servo.finish(obs, plan, c)
            assert not any(m["phase"] in ("transport", "place", "release") for m in log)
            assert servo.previous_miss is c
    assert log[-1]["phase"] == "clear"
    assert all(m["arm"] == "right" for m in log)
    assert env.steps == sum(m["steps"] for m in log)


def test_keep_specialized_approaches():
    servo = transfer.TransferServo(Scene(.3), perf_counter(), [])
    finish = Mock()
    with patch.object(transfer.dojo_feedback.FeedbackServo, "finish", finish):
        servo.finish(None, None, np.zeros(3))
    finish.assert_called_once()
