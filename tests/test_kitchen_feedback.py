from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from airdive.api import Arm, Camera
from airdive.planner import PlanningError
from airdive_casa import adapter
from airdive_kitchen import evaluate, policy
from scripts import kitchen_feedback as feedback


def view():
    k = np.array([[300., 0., 20.], [0., 300., 120.], [0., 0., 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.
    return Camera(np.zeros((240, 320, 3), np.uint8), np.ones((240, 320)), k, pose)


class Servo:
    def __init__(self, stop_after=None, blocked=False):
        self.done = False
        self.stop_after = stop_after
        self.blocked = blocked
        self.log = []
        self.env = NS(proprio=lambda: {"right": Arm(np.array([.24, 0., .36]), .4)},
                      observe=lambda: NS(instruction="close the lid", table_z=0.))

    def move(self, arm, xyz, opening, yaw, phase, **kwargs):
        assert not self.done
        actual = self.log[-1]["actual"] if self.blocked and phase == "seat drawer" else xyz
        self.log.append(dict(actual=actual, phase=phase, xyz=xyz, yaw=yaw, opening=opening,
                             error_m=float(np.linalg.norm(actual-xyz))))
        if self.stop_after and phase == self.stop_after:
            self.done = True


def trial(servo, frame, text, box=None):
    detail = {}
    feedback.execute(servo, feedback.prior.parse(text)[0], frame, np.zeros(3), np.eye(3), text,
                     NS(result=lambda: box), detail)
    return detail


@pytest.mark.parametrize("stop, blocked, extras", [
    ("slide closed", False, 0), ("seat drawer", False, 1), (None, True, 1), (None, False, 5)
])
def test_push_checks_contact_and_termination(monkeypatch, stop, blocked, extras):
    y, z = np.meshgrid(np.linspace(-.18, -.70, 100), np.linspace(-.23, 0., 80))
    x = np.where(z < -.02, .05, .29)
    scene = (np.stack([x, y, z], -1), z < 0)
    monkeypatch.setattr(feedback.prior, "scene", lambda *a: scene)
    servo = Servo(stop, blocked)
    info = trial(servo, view(), "Close the right drawer")
    pushes = [m for m in servo.log if m["phase"] == "seat drawer"]
    assert len(pushes) == extras
    assert all(m["pitch"] == info["pitch"] for m in pushes)
    if blocked:
        assert info["extra_advances_m"] == [0.]
    assert servo.log[-1]["phase"] == (stop or "withdraw")
    assert adapter.action is feedback.prior._action


def test_wide_view_recovers_distant_colored_item_and_rejects_tall_tap(monkeypatch):
    primary, wide = view(), view()
    primary.depth[130:206, 141:241] = 1.16
    primary.depth[62:74, 225:237] = .90
    wide.depth[55:76, 226:247] = .94
    wide.rgb[55:76, 226:247] = [186, 107, 32]
    render = Mock(return_value=wide)
    monkeypatch.setattr(feedback, "wide_view", render)
    servo = Servo()
    detail = trial(servo, primary, "Put the tangerine in the sink.")
    assert detail["wide_view"] and detail["color_match"]
    assert len(detail["candidates"]) == 1 and detail["reach_m"] > .64
    assert detail["pitch"] > 0
    assert all(np.isfinite(detail["pitch_axis"]))
    assert np.dot(detail["pitch_axis"][:2], detail["grasp"]) == pytest.approx(0.)
    assert next(m for m in servo.log if m["phase"] == "grasp")["pitch"] == detail["pitch"]
    assert adapter.action is feedback.prior._action


def test_no_false_pick_when_model_presents_basin_without_source(monkeypatch):
    primary = view()
    primary.depth[130:206, 141:241] = 1.16
    primary.depth[62:74, 225:237] = .90
    monkeypatch.setattr(feedback, "wide_view", lambda env: primary)
    servo = Servo()
    with pytest.raises(PlanningError):
        trial(servo, primary, "Put the ice cube in the sink.", (400, 550, 500, 700))
    assert not servo.log


def test_reachable_cube_uses_existing_route(monkeypatch):
    frame = view()
    frame.depth[65:81, 130:146] = .95
    frame.rgb[65:81, 130:146] = [115, 157, 187]
    route = Mock()
    monkeypatch.setattr(feedback.prior, "execute", route)
    trial(Servo(), frame, "Put the ice cube in the sink.")
    assert route.call_count == 1


def test_moving_wrist_is_excluded_from_second_height_estimate(monkeypatch):
    first, second = view(), view()
    first.depth[156:196, 116:156] = .98
    first.depth[166:186, 126:146] = .96
    second.depth[58:99, 144:186] = .80
    second.depth[95:110, 175:193] = .60
    first.depth[95:110, 175:193] = .60
    second.depth[65:84, 206:228] = .49
    monkeypatch.setattr(feedback.sensor, "observe", lambda *a: (second, None, None))
    detail = trial(Servo(), first, "Close the blender lid")
    assert detail["reobserved"] and detail["static_rim_pixels"] > 10
    assert .425 < detail["release"] < .45


def test_fingerprint_and_clock(monkeypatch):
    parent = feedback.prior.fingerprint()
    def main():
        assert evaluate.original.fingerprint() == feedback.fingerprint() != parent
        assert evaluate.original.rollout is evaluate.rollout
        assert policy.execute is feedback.execute
    monkeypatch.setattr(evaluate.original, "main", main)
    feedback.main()
    assert parent == feedback.prior.fingerprint()
    assert policy.execute is feedback.prior._execute
