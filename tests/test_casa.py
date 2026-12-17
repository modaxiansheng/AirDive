"""The RoboCasa adapter can be checked without importing Gym or MuJoCo."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive.api import Target
from airdive_casa import adapter, evaluate


DOWN = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])


class Gym:
    def __init__(self):
        self.command = []
        self.closed = False
        self.unwrapped = self
        cc = NS(part_controllers={"right": NS(input_ref_frame="base")},
                get_controller_base_pose=lambda side: (np.zeros(3), np.eye(3)))
        robot = NS(eef_site_id={"right": 0}, composite_controller=cc)
        model = NS(stat=NS(extent=1.), vis=NS(map=NS(znear=.1, zfar=10.)),
                   camera_name2id=lambda key: {adapter.VIEW: 0}[key], cam_fovy=[90.])
        data = NS(cam_xpos=np.array([[0., 0., 1.8]]), cam_xmat=np.eye(3)[None],
                  site_xpos=np.array([[0., 0., 1.]]), site_xmat=DOWN[None])
        self.env = NS(sim=NS(data=data, model=model), robots=[robot])
        self.raw = {
            adapter.IMAGE: np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3),
            adapter.IMAGE + "_depth": np.full((12, 12, 1), .9/.99),
            adapter.LANGUAGE: "Close the drawer.",
            "state.gripper_qpos": np.array([.02, -.02]),
            "hidden_object_pose": object(),
        }

    def reset(self, seed):
        assert seed == 7
        return self.raw, {"success": False}

    def step(self, cmd):
        self.command.append(cmd)
        self.env.sim.data.site_xpos[0, 0] += .0006
        return self.raw, 1., False, False, dict(success=len(self.command) == 2)

    def close(self):
        self.closed = True


def test_native_score_measured_motion_and_sensor_coordinates(monkeypatch):
    gym = Gym()
    ticks = iter([1., 1.01, 1.06, 1.06, 1.065])
    monkeypatch.setattr(adapter, "time", NS(perf_counter=lambda: next(ticks)))
    env = adapter.Kitchen(gym, 7, 10)
    obs = env.reset()
    assert obs.instruction == "Close the drawer."
    assert not hasattr(obs, "hidden_object_pose")
    assert obs.arms["right"].opening == pytest.approx(.5)
    np.testing.assert_allclose(obs.camera.depth, 1.)
    assert obs.table_z == pytest.approx(.8)
    np.testing.assert_array_equal(obs.camera.rgb, gym.raw[adapter.IMAGE])
    goal = Target("right", np.array([.1, 0., 1.]), 1.)
    assert not env.step(goal)
    assert not env.result()["success"]
    assert env.timing()["first_motion_ms"] is None
    assert env.step(goal)
    assert env.timing()["first_motion_ms"] == pytest.approx(65.)
    assert env.timing()["first_motion_m"] == pytest.approx(.0012)
    assert env.timing()["control_hz"] == pytest.approx(20.)
    assert env.result()["success"] is True
    with pytest.raises(RuntimeError):
        env.step(goal)


def test_action_preserves_base_and_rotates_world_delta():
    basis = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    target = Target("right", np.array([.02, .1, -.005]), 0.)
    cmd = adapter.action(target, np.zeros(3), DOWN, basis)
    np.testing.assert_allclose(cmd["action.end_effector_position"], [1., -.4, -.1])
    np.testing.assert_allclose(cmd["action.end_effector_rotation"], 0.)
    np.testing.assert_allclose(cmd["action.base_motion"], 0.)
    np.testing.assert_allclose(cmd["action.control_mode"], 0.)
    np.testing.assert_allclose(cmd["action.gripper_close"], [1.])


def test_budget_and_early_exit(monkeypatch):
    gym = Gym()
    env = adapter.Kitchen(gym, 7, 1)
    monkeypatch.setattr(adapter, "make", lambda **kw: env)

    def one_step(env, obs, planner, **kwargs):
        assert env.step(Target("right", np.array([.1, 0., 1.]), 0.))
        return dict(first_move_ms=0., result=env.result())

    monkeypatch.setattr(evaluate, "rollout", one_step)
    data = evaluate.episode({}, None, 1)
    assert data["first_motion_ms"] is None
    assert data["first_command_ms"] == 0.
    assert data["result"]["success"] is False
    assert gym.closed
