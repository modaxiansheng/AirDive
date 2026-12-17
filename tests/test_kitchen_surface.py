"""Calibrated button press tests with generated depth and no simulator state."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.planner import Plan, PlanningError
from airdive_casa import adapter
from scripts import kitchen_surface as surface


BOX = (455, 440, 545, 560)


def panel(angle=0., rise=0.):
    rgb = np.zeros((240, 320, 3), np.uint8)
    K = np.array([[315., 0., 159.5], [0., 315., 119.5], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    T[:3, 3] = [.75, .4, 1.6]
    normal = np.array([np.cos(angle), np.sin(angle), 0.])
    y, x = np.indices(rgb.shape[:2])
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays = pixels @ (T[:3, :3] @ np.linalg.inv(K)).T
    depth = np.full(x.shape, .65 * normal[0])
    depth[107:133, 147:173] -= rise
    return Camera(rgb, depth / (rays @ normal), K, T), normal


@pytest.mark.parametrize("angle", [0., .45, -.65])
def test_local_normal_and_raised_cap_ignore_distant_surfaces(angle):
    frame, normal = panel(angle, .006)
    frame.depth[:, 110:121] = 1.4
    frame.depth[::7, ::5] = np.nan
    target = surface.button(frame, BOX)
    np.testing.assert_allclose(target.inward, normal, atol=.01)
    expected = frame.T[:3, 3] + [.65 - .006/normal[0], 0., 0.]
    np.testing.assert_allclose(target.point, expected, atol=.0005)
    assert target.support > 100
    assert target.residual < .001


def test_vertical_panel_checks_and_missing_returns():
    frame, _ = panel()
    with pytest.raises(PlanningError, match="compact"):
        surface.button(frame, (0, 0, 1000, 1000))
    frame.T[:3, :3] = np.diag([1., -1., -1.])
    with pytest.raises(PlanningError, match="vertical"):
        surface.button(frame, BOX)
    frame.depth[110:130, 145:175] = np.nan
    with pytest.raises(PlanningError, match="lacks valid depth"):
        surface.button(frame, BOX)


class Environment:
    def __init__(self, success=False, blocked=False):
        self.start = perf_counter()
        self.max_steps = 450
        self.steps = 0
        self.hand = Arm(np.array([1.10, .4, 1.5]), 1.)
        self.commands = []
        self.blocked = blocked
        self.stop = success
        self.success = False

    def proprio(self):
        return {"right": self.hand}

    def step(self, target):
        assert not self.success
        self.steps += 1
        self.commands.append(target)
        if self.blocked and target.xyz[0] > 1.39:
            return False
        self.hand = Arm(target.xyz.copy(), target.opening)
        self.success = bool(self.stop and self.hand.xyz[0] > 1.395)
        return self.success

    def result(self):
        return {"success": self.success}


@pytest.mark.parametrize("stop, blocked", [(True, False), (False, True), (False, False)])
def test_press_stops_on_native_success_or_stall_and_restores_adapter(stop, blocked):
    env = Environment(stop, blocked)
    frame, normal = panel()
    obs = Observation("Press the start button on the microwave.", frame, env.proprio(), 0.)
    planner = SimpleNamespace(predict=lambda *args: Plan("press", BOX, BOX))
    action = adapter.action
    log = surface.rollout(env, obs, planner, "stream", 1)
    assert adapter.action is action
    assert not log["auxiliary_rgbd"] and log["failure"] is None
    assert log["result"]["success"] is stop
    np.testing.assert_allclose(log["plans"][0]["direction"], normal)
    assert all(cmd.opening == 0 for cmd in env.commands)
    assert all(np.allclose(cmd.xyz[1:], [.4, 1.6]) for cmd in env.commands)
    assert log["moves"][-1]["phase"] == ("press button" if stop else "withdraw")
    if blocked:
        assert log["plans"][0]["advances_m"][-1] == pytest.approx(0.)
        assert max(cmd.xyz[0] for cmd in env.commands) < 1.4


def test_other_instructions_retain_feedback(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(surface.evaluate, "rollout", lambda *args: sentinel)
    obs = SimpleNamespace(instruction="Close the left drawer.")
    assert surface.rollout(None, obs, None, "stream", 1) is sentinel
    assert surface.fingerprint() != surface.feedback.fingerprint()


@pytest.mark.parametrize("scenario", ["free", "ends", "blocked", "limited", "stalled"])
def test_drawer_extension_bounded_by_motion_and_remaining_steps(monkeypatch, scenario):
    servo = SimpleNamespace(env=SimpleNamespace(steps=0, max_steps=45 if scenario == "limited" else 450),
                            log=[], done=False)
    detail = {"pitch": 1.04}
    position = np.array([.0, -.3, .9])

    def move(arm, xyz, opening, yaw, phase, **kwargs):
        assert not servo.done
        servo.env.steps += 5
        if phase == "follow drawer":
            assert xyz[0] <= .16
            assert xyz[1] == position[1] and xyz[2] == position[2]
            if scenario == "blocked":
                xyz = servo.log[-1]["actual"]
            elif scenario == "ends":
                servo.done = True
        servo.log.append(dict(actual=xyz, phase=phase, error_m=0.))

    servo.move = move

    def first_pass(*args):
        detail["extra_advances_m"] = [.012, .014, .002 if scenario == "stalled" else .014]
        servo.log.append(dict(phase="seat drawer", actual=position, error_m=.002))
        servo.move("right", position, 0., 0., "withdraw")

    monkeypatch.setattr(surface, "_slide", first_pass)
    surface.follow_drawer(servo, None, None, np.eye(3), "", None, detail)
    extras = detail.get("contact_advances_m", [])
    if scenario == "free":
        assert .10 < sum(extras) <= .16
    elif scenario in ("ends", "blocked"):
        assert len(extras) == 1
    else:
        assert not extras
    assert servo.log[-1]["phase"] == ("follow drawer" if scenario == "ends" else "withdraw")
    assert servo.move is move
