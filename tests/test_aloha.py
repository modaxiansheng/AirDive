"""CPU-only geometry, contact gating and native timing checks with public inputs."""
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from airdive.language import roles
from airdive.planner import Plan, PlanningError
from airdive_aloha import evaluate as ev, policy


def forward(arm, command):
    """Reconstruct the robot calibration site by composing its link transforms."""
    base = -1 if arm == "left" else 1
    position = np.array([base * .469, .5, .12705])
    frame = Rotation.from_euler("z", 0. if arm == "left" else np.pi)
    for axis, angle, link in zip("zyyxyx", command,
                                 ([0, 0, 0], [.05955, 0, .3], [.2, 0, 0], [.1, 0, 0],
                                  [.069744, 0, 0], [.15, 0, 0])):
        frame = frame * Rotation.from_euler(axis, angle)
        position += frame.apply(link)
    return position, frame.apply([0, 1, 0])


@pytest.mark.parametrize("arm,point,side", [
    ("right", [.19, .43, .014], False), ("left", [-.08, .54, .17], False),
    ("right", [.01, .5, .13], False), ("left", [-.014, .5, .12], True)])
def test_end_effector_solution(arm, point, side):
    cmd = policy.joints(arm, point, 1., side=side)
    pos, jaw = forward(arm, cmd)
    np.testing.assert_allclose(pos, point, atol=1e-7)
    np.testing.assert_allclose(abs(jaw), [0, 0, 1] if side else [0, 1, 0], atol=1e-7)
    with pytest.raises(PlanningError):
        policy.joints(arm, [0, 0, 5], 0.)


class Environment:
    """Only camera calibration, metric depth and the two hand sites are available."""
    def __init__(self):
        self.spec = NS(max_episode_steps=300)
        self.rgb = np.zeros((480, 640, 3), np.uint8)
        self.depth = np.full((480, 640), .8)
        self.rgb[270:284, 360:374, 0] = 255
        self.depth[270:284, 360:374] = .73
        self.rgb[274:290, 238:282, 2] = 255
        self.depth[274:290, 238:282] = .728
        self.sites = {f"cali_{arm}_site1": np.zeros(3) for arm in ("left", "right")}
        self.physics = NS(named=NS(data=NS(site_xpos=self.sites)),
                          model=NS(name2id=lambda name, kind: 0, cam_fovy=[78.]),
                          data=NS(cam_xmat=np.eye(3)[None], cam_xpos=[[0., .6, .8]]),
                          render=lambda **kwargs: self.depth)
        self.unwrapped = NS(_env=NS(physics=self.physics))
        self.n = 0

    def reset(self, seed):
        self.n = 0
        return dict(pixels=dict(top=self.rgb), agent_pos=np.zeros(14)), {}

    def step(self, action):
        assert action.shape == (14,)
        assert np.all((action.reshape(2, 7) >= policy.LOW) & (action.reshape(2, 7) <= policy.HIGH))
        self.n += 1
        self.sites["cali_left_site1"][0] = .003
        self.sites["cali_right_site1"][0] = .0005 * self.n
        return dict(agent_pos=action), int(self.n == 85), False, self.n == 300, dict(is_success=False)


def test_depth_grounding_and_model_disagreement():
    env = Environment()
    frame, z = ev.camera(env.physics, env.rgb)
    assert z == pytest.approx(0.)
    assert frame.rgb.shape == (240, 240, 3)
    box = (663, 625, 726, 687)
    source = policy.locate(frame, z, "red", box)
    np.testing.assert_allclose(source.xy, [.116, .509], atol=.003)
    with pytest.raises(PlanningError):
        policy.locate(frame, z, "red", (0, 0, 50, 50))


def test_ignores_idle_arm_drift_and_preserves_native_success():
    env = Environment()
    steps = ev.NativeSteps(env, env.physics, perf_counter(), np.zeros(14))
    command = np.zeros(14)
    command[7] = .01
    steps("approach", command)
    assert steps.motion is None
    steps("approach", command)
    assert steps.motion["arm"] == "right" and steps.motion["step"] == 2
    assert steps.motion["displacement_m"] == pytest.approx(.001)
    env.step = lambda action: (dict(agent_pos=action), 4, True, False, dict(is_success=True))
    assert steps("receive", command)[1]
    assert steps.success and max(steps.rewards) == 4
    with pytest.raises(RuntimeError):
        steps("release", command)


class Planner:
    def predict(self, rgb, instruction, history, trace):
        assert roles(instruction)[0] == "pick"
        assert rgb.shape == (240, 240, 3) and history == []
        return Plan("pick", (663, 625, 726, 687), (150, 625, 348, 714))


@pytest.mark.parametrize("job", ev.JOBS)
def test_synthetic_episodes_keep_partial_reward_separate(tmp_path, job):
    record = ev.episode(Environment(), job, Planner(), perf_counter(), tmp_path / "test.png")
    assert record["failure"] is None
    assert record["first_motion_ms"] is not None
    assert record["result"] == dict(success=False, score=1., final_reward=0., truncated=False)
    assert sum(m["steps"] for m in record["moves"]) == record["steps"] < record["budget"]
    assert record["moves"][-1]["phase"] == ("insert" if "Insertion" in job["task"] else "release")


def test_no_descent_after_rejected_model_response(tmp_path):
    planner = NS(predict=lambda *args: Plan("pick", (0, 0, 1, 1), (2, 2, 3, 3)))
    record = ev.episode(Environment(), ev.JOBS[0], planner, perf_counter(), tmp_path / "test.png")
    assert record["failure"]
    assert [m["phase"] for m in record["moves"]] == ["source approach"]
