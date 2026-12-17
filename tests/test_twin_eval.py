"""Geometry and EE trajectory checks with no simulator, expert or object state."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from airdive.adapters import robotwin
from airdive.api import Arm, Camera, Observation
from airdive.planner import Plan, PlanningError
from scripts import twin_eval as twin
from scripts.motion_eval import Measured


def table(text="press the stapler"):
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    K = np.array([[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.74
    camera = Camera(rgb, np.ones((240, 320)), K, T)
    arms = {s: Arm(np.array([x, -.18, .95]), 1.) for x, s in ((-.30, "left"), (.30, "right"))}
    return Observation(text, camera, arms, .74)


def test_stapler_suppresses_distractor_even_with_wrong_region():
    obs = table()
    obs.camera.depth[100:144, 166:176] = .953
    obs.camera.depth[50:75, 264:320] = .866
    obs.camera.depth[72:75, 264:320] = .967
    scene = list(twin.parts(obs))
    assert len(scene) == 2
    p, dest = twin.resolve(scene, "stapler", (800, 180, 1000, 330))
    assert dest is None
    assert p.xy[0] == pytest.approx(.025, abs=.002)
    assert p.height == pytest.approx(.047)
    assert twin.approach(obs, "stapler", p, dest)[0] == "right"


def test_two_bowls_require_distinct_visible_components():
    obs = table("stack the bowls")
    y, x = np.indices(obs.camera.depth.shape)
    for cx in (94, 235):
        r = np.hypot(x-cx, y-140)
        obs.camera.depth[r < 31] = .985
        obs.camera.depth[(r < 31) & (r > 28)] = .94
    parts = list(twin.parts(obs))
    assert len(parts) == 2
    first = parts[0]
    assert .065 < first.rim < .074
    a, b = twin.resolve(parts, "bowl", first.box, np.add(first.box, 1))
    assert a is first and b is not a
    _, p, _ = twin.approach(obs, "bowl", a, b)
    assert np.linalg.norm(p[:2] - a.xy) == pytest.approx(a.rim-.004)
    with pytest.raises(PlanningError, match="distinct"):
        twin.resolve([first], "bowl", first.box, first.box)


def test_alternative_wrist_angles_keep_the_pinch_position_and_other_arm():
    poses = {key: np.array([x, 0., 1., .5, -.5, .5, .5])
             for key, x in (("left", -.2), ("right", .2))}
    openings = {"left": 1., "right": .3}
    target = twin.Reach("left", np.array([-.18, .04, .87]), 1., .3, .5, .8)
    upright = robotwin._action(target, poses, openings).reshape(2, 8)
    inclined = twin.action(target, poses, openings).reshape(2, 8)
    np.testing.assert_allclose(robotwin._pinch(inclined[0]), robotwin._pinch(upright[0]))
    np.testing.assert_allclose(inclined[1], upright[1])
    assert not np.allclose(inclined[0, 3:7], upright[0, 3:7])


class Fake:
    def __init__(self, obs):
        self.steps, self.max_steps = 0, 80
        self.arms = dict(obs.arms)
        self.commands = []

    def proprio(self):
        return self.arms

    def step(self, cmd):
        self.commands.append(cmd)
        self.steps += 1
        self.arms[cmd.arm] = Arm(cmd.xyz, cmd.opening)
        return self.steps >= self.max_steps

    def result(self):
        return dict(success=False)


def test_stalled_step_changes_pose_instead_of_reissuing_the_same_command():
    obs = table()
    env = Fake(obs)
    step = env.step
    def stall(cmd):
        if not cmd.lean:
            env.steps += 1
            return False
        return step(cmd)
    env.step = stall
    measured = Measured(env, obs.arms)
    servo = twin.Feedback(measured)
    servo.move("left", [-.25, .05, .88], 1., 0., "approach")
    assert env.steps == 2
    assert measured.measurement["step"] == 2
    assert servo.log[0]["lean"] > 0.


def test_visual_fallback_is_measured_and_uses_native_verdict():
    obs = table("click the bell")
    env = Fake(obs)
    box = (440, 390, 570, 530)
    planner = SimpleNamespace(predict=lambda *_: Plan("press", box, box))
    r = twin.rollout(env, obs, planner, max_plans=1)
    assert r["plans"][0]["projected"]
    assert r["result"]["success"] is False
    assert r["motion"]["displacement_m"] > .001
    assert r["first_motion_ms"] >= r["first_move_ms"]
    assert env.commands[0].opening == 1
    assert sum(m["steps"] for m in r["moves"]) == env.steps
    json.dumps(r, allow_nan=False)
