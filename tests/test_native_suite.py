"""Native benchmark contracts without a simulator or model checkpoint."""
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive.api import Camera, Target
from airdive.planner import PlanningError
from scripts import native_suite as suite


@pytest.mark.parametrize("nested", [False, True])
def test_jobs_and_controller(monkeypatch, nested):
    assert suite.JOBS == [dict(task=t, seed=s) for t in ("Lift", "Stack") for s in (7, 8, 9)]
    assert len(bytes.fromhex(suite.fingerprint())) == 32
    parts = {"right": {"type": "OSC_POSE"}}
    cfg = {"body_parts": {"arms": parts} if nested else parts}
    fake = NS(load_composite_controller_config=lambda controller: cfg,
              make=lambda task, **settings: settings)
    monkeypatch.setitem(sys.modules, "robosuite", fake)
    monkeypatch.setattr(suite.random, "seed", lambda seed: None)
    monkeypatch.setattr(np.random, "seed", lambda seed: None)
    settings = suite.make(suite.JOBS[0])
    assert settings["seed"] == 7 and settings["robots"] == "Panda"
    assert settings["control_freq"] == 20 and not settings["use_object_obs"]
    assert settings["controller_configs"] == cfg


def test_rgbd_grounding_and_ambiguity():
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    depth = np.ones((100, 100), np.float32)
    for x, channel in ((10, 0), (40, 0), (70, 1)):
        rgb[20:40, x:x+20, channel] = 240
        depth[20:40, x:x+20] = .96
    rgb[60:90, 10:40, 0] = 240  # Flush table texture, no height.
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = 1.
    frame = Camera(rgb, depth, np.diag([500., 500., 1.]), transform)
    scene = suite.cubes(frame, 0.)
    src, dst = suite.candidates(scene, suite.INSTRUCTIONS["Stack"])
    assert len(src) == 2 and len(dst) == 1
    with pytest.raises(PlanningError, match="Ambiguous"):
        suite.select(src, None)
    with pytest.raises(PlanningError, match="No graspable"):
        suite.select([], None)
    cube, score = suite.select(src, (400, 200, 600, 400))
    assert score == 1. and cube.top == pytest.approx(.04)
    np.testing.assert_allclose(cube.xy, [.09504, -.05664], atol=1e-5)
    assert suite.candidates(scene, "Pick up the green cube") == [dst]


@pytest.mark.parametrize("modern", [False, True])
def test_motion_is_measured_from_feedback(monkeypatch, modern):
    now = [1.]
    clock = NS(perf_counter=lambda: now[0], sleep=lambda t: now.__setitem__(0, now[0]+t))
    monkeypatch.setattr(suite, "time", clock)
    data = NS(site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3)[None])
    cc = NS(part_controllers={"right": NS(input_ref_frame="base")},
            get_controller_base_pose=lambda side: (np.zeros(3), np.eye(3)))
    robot = NS(eef_site_id={"right": 0} if modern else 0, composite_controller=cc)
    raw = {"robot0_gripper_qpos": np.array([.02, -.02])}

    def step(action):
        data.site_xpos[0, 0] += .0006
        now[0] += .002
        return raw, 1., False, {}  # Reward does not determine success.

    native = NS(robots=[robot], sim=NS(data=data), step=step, horizon=5,
                _check_success=lambda: data.site_xpos[0, 0] > .001)
    env = suite.Feedback(native, raw)
    target = Target("right", np.array([.03, 0., 0.]), 1.)
    assert not env.step(target) and env.motion is None
    assert env.step(target) and env.success is True
    assert env.motion["step"] == 2 and env.motion["ms"] == pytest.approx(52.)
    assert env.motion["displacement_m"] == pytest.approx(.0012)
    assert len(env.actions[0]["action"]) == 7
    assert env.actions[1]["start_ms"] == pytest.approx(50.)
