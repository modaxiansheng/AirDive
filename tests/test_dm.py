"""Simulator-free Jaco geometry, actuator limits and scoring checks."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive.api import Camera
from airdive.planner import PlanningError
from airdive_dm import evaluate, jaco


def table():
    rgb = np.zeros((200, 200, 3), dtype=np.uint8)
    depth = np.ones((200, 200))
    K = np.array([[500., 0, 100], [0, 500., 100], [0, 0, 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.
    depth[95:107, 84:116] = .975
    depth[22:38, 30:50] = .86  # A suspended component.
    return Camera(rgb, depth, K, T)


def test_model_region_must_agree_with_supported_component():
    frame = table()
    plane, found = jaco.proposals(frame)
    assert plane == 0. and len(found) == 1
    np.testing.assert_allclose(found[0].top, [0, 0, .025], atol=.002)
    assert jaco.select(found, (400, 450, 600, 550), frame, plane) is found[0]
    assert jaco.select(found, (130, 80, 290, 210), frame, plane) is None
    assert jaco.select(found, None, frame, plane) is None
    assert jaco.select([], (400, 450, 600, 550), frame, plane) is not None


def test_damped_joint_command_obeys_limits_at_singularities():
    jac = np.eye(6)
    jac[2, 2] = 0.
    limits = np.full(6, .05)
    rates = jaco.velocity(jac, np.array([.2, -.1, .5]), np.zeros(3), limits)
    assert rates[0] > 0. > rates[1]
    assert rates[2] == 0.
    assert np.all(np.abs(rates) <= limits + 1e-9)
    with pytest.raises(PlanningError):
        jaco.velocity(jac, np.full(3, np.nan), np.zeros(3), limits)


@pytest.mark.parametrize("reward", [0., .2, 1.])
def test_rollout_collects_every_native_reward_without_boolean_verdict(monkeypatch, reward):
    class Trial:
        physics = None
        count = 0
        def reset(self):
            self.count = 0

        def control_timestep(self):
            return .0001

        def step(self, action):
            self.count += 1
            return NS(last=lambda: self.count >= 3, reward=reward)

    env = Trial()
    stub = NS(position=lambda: np.array([0., 0., .3 - .0006*env.count]),
              command=lambda *_: np.zeros(9))
    monkeypatch.setattr(jaco, "Jaco", lambda env: stub)
    monkeypatch.setattr(jaco, "observe", lambda _: table())
    planner = NS(predict=lambda *_: NS(source=(400, 450, 600, 550)))
    result = evaluate.run(env, planner, "reach", "brick")
    assert result["steps"] == 3 and result["rewards"] == [reward]*3
    assert result["first_motion_m"] == pytest.approx(.0012)
    assert "success" not in result["result"]
    assert result["result"]["episode_return"] == pytest.approx(reward*3)
    assert result["result"]["mean_reward"] == pytest.approx(reward)
    json.dumps(result, allow_nan=False)
