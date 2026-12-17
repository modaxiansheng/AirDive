"""CPU-only contracts for the adaptive RGB-D controller and motion clock."""
import json
from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from airdive import control
from airdive.api import Arm, Camera, Observation
from airdive.geometry import contact
from airdive.planner import Plan, PlanningError
from scripts import dojo_adaptive as adaptive, motion_eval


FULL = (0, 0, 1000, 1000)
STACK = "Stack the three cubes."


def scene(instruction="Lift the handle."):
    rgb = np.full((192, 256, 3), 125, np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    intrinsics = np.array([[500., 0, 128], [0, 500., 96], [0, 0, 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    arms = {side: Arm(np.array([x, -.17, .92]), 1.)
            for side, x in (("left", -.21), ("right", .21))}
    return Observation(instruction, Camera(rgb, depth, intrinsics, pose), arms, .7)


def cubes(xs=(48, 112, 205)):
    obs = scene(STACK)
    for x in xs:
        region = np.s_[86:107, x-10:x+11]
        obs.camera.depth[region] = .96
        obs.camera.rgb[region] = (50, 180, 42)
    return obs


@pytest.mark.parametrize("compact", [False, True])
def test_finger_touching_the_crop_does_not_raise_grasp_height(compact):
    obs = cubes((106,))
    # The visible finger adjoins the cube, masking its last two pixel columns.
    obs.arms["left"].xyz[:] = [.02, 0., .862]
    obs.camera.depth[76:117, 115:154] = .81
    result = adaptive.pinch(obs, FULL, block=compact)
    assert result.top == pytest.approx(.74, abs=.001)
    assert .71 < result.xyz[2] < .73
    np.testing.assert_allclose(result.xyz[:2], [-.044, 0], atol=.004)
    assert .028 < result.span < .045


def test_nearly_level_jaw_does_not_reenter_the_unmasked_fallback():
    obs = cubes((106,))
    obs.arms["left"].xyz[:] = [.02, 0., .776]
    obs.camera.depth[76:117, 115:154] = .949
    # The former height-only check accepted this unmasked point on the jaw.
    # The tops differ by 11 mm but the grasps are separated by 55.55 mm.
    old = contact(obs, FULL)
    assert old.top == pytest.approx(.751, abs=.0001)
    assert old.xyz[0] == pytest.approx(.011388, abs=.0001)
    fixed = adaptive.pinch(obs, FULL)
    assert fixed.top == pytest.approx(.740, abs=.0001)
    np.testing.assert_allclose(fixed.xyz[:2], [-.04416, 0.], atol=.0001)
    assert np.linalg.norm(old.xyz[:2] - fixed.xyz[:2]) > .055


@pytest.mark.parametrize("angle", [0., .6, -1.2])
def test_handle_prefers_thin_middle_between_wide_ends(angle):
    obs = scene()
    y, x = np.indices(obs.camera.depth.shape)
    x, y = x - 128, 96 - y
    direction = np.array([np.cos(angle), np.sin(angle)])
    along = abs(x * direction[0] + y * direction[1])
    across = abs(y * direction[0] - x * direction[1])
    obs.camera.depth[(along <= 51) & (across <= 6)] = .97
    obs.camera.depth[(along > 33) & (along <= 51) & (across <= 19)] = .945
    grasp = adaptive.pinch(obs, FULL)
    assert .012 < grasp.span < .028
    assert np.linalg.norm(grasp.xyz[:2]) < .035
    assert grasp.top == pytest.approx(.755, abs=.001)
    assert grasp.xyz[2] == pytest.approx(.713, abs=.002)
    assert abs(direction @ [np.cos(grasp.yaw), np.sin(grasp.yaw)]) > .99


@pytest.mark.parametrize("case", ["empty", "invalid", "speck", "arm_only"])
def test_no_usable_foreground_is_a_planning_rejection(case):
    obs = scene()
    if case == "invalid":
        obs.camera.depth.fill(np.nan)
    if case == "speck":
        obs.camera.depth[90:92, 120:122] = .96
    if case == "arm_only":
        obs.arms["right"].xyz[:] = [0., 0., .858]
        obs.camera.depth[78:114, 110:146] = .81
    with pytest.raises(PlanningError):
        adaptive.pinch(obs, FULL)


class ArmStub:
    """Record actual encoder observations separately from commanded targets."""

    def __init__(self, obs, *, aperture=.25, budget=120):
        self.steps, self.max_steps = 0, budget
        self.arms = {name: Arm(arm.xyz.copy(), arm.opening) for name, arm in obs.arms.items()}
        self.aperture = aperture
        self.observe = Mock(return_value=obs)
        self.result = Mock(return_value=dict(success=False, score=20.))

    def proprio(self):
        return self.arms

    def step(self, target):
        self.steps += 1
        self.arms[target.arm] = Arm(target.xyz.copy(), max(target.opening, self.aperture))
        return self.steps >= self.max_steps


def model_plan(rgb, instruction, history, trace, source_ready):
    trace.model, trace.total_ms, trace.tokens = "mock-vlm", 1., 5
    box = (125, 400, 255, 600)
    source_ready("lift", box)
    return Plan("lift", box, box)


@pytest.mark.parametrize("mode", ["serial", "stream"])
def test_geometry_then_model_uses_the_fresh_observation(mode):
    obs, second = cubes(), cubes((48, 112))
    env, model = ArmStub(obs), Mock()
    env.observe.return_value = second
    model.predict.side_effect = model_plan
    raw = adaptive.measured(env, obs, model, mode=mode, max_plans=2)
    first, last = raw["plans"]
    assert first["model"] == "rgbd-components" and first["action"] == "pick"
    assert first["tokens"] == 0 and first["first_token_ms"] is None
    assert json.loads(first["text"])[0] == "pick"
    assert last["model"] == "mock-vlm" and last["action"] == "lift"
    model.predict.assert_called_once()
    assert model.predict.call_args.args[0] is second.camera.rgb
    assert model.predict.call_args.args[2][0].endswith(" released")
    phases = [move["phase"] for move in raw["moves"]]
    assert phases.count("transport") == phases.count("release") == 1
    assert phases[-3:] == ["lower", "grasp", "lift"]
    assert raw["motion"]["displacement_m"] >= .001
    assert raw["first_motion_ms"] == raw["motion"]["ms"]
    assert raw["measurement_sha"] == sha256(Path(motion_eval.__file__).read_bytes()).hexdigest()
    sources = ("dojo_adaptive.py", "dojo_blocks.py", "dojo_language.py", "dojo_vlm.py")
    source = b"".join(Path(adaptive.__file__).with_name(name).read_bytes() for name in sources)
    assert raw["controller_sha"] == sha256(source).hexdigest()
    assert raw["result"] == env.result.return_value


def test_empty_grasp_prevents_transport_and_preserves_native_failure():
    obs, model = cubes(), Mock()
    env = ArmStub(obs, aperture=0.)
    raw = adaptive.measured(env, obs, model, max_plans=1)
    model.predict.assert_not_called()
    assert "grasp" in raw["plans"][0]["rejected"]
    assert "transport" not in [move["phase"] for move in raw["moves"]]
    assert raw["result"]["success"] is False


def test_empty_scene_logs_rejection_without_fabricating_motion():
    obs, model = scene(), Mock()
    model.predict.side_effect = model_plan
    raw = adaptive.measured(ArmStub(obs), obs, model, max_plans=1)
    assert raw["steps"] == 0 and raw["moves"] == []
    assert raw["first_motion_ms"] is raw["motion"] is raw["first_move_ms"] is None
    assert "rejected" in raw["plans"][0]


@pytest.mark.parametrize("active_delta", [.0003, .0006])
def test_first_motion_requires_measured_commanded_arm_displacement(active_delta):
    obs, model = cubes((48,)), Mock()
    model.predict.side_effect = model_plan
    env = ArmStub(obs, budget=2)

    def encoder_step(target):
        assert target.arm == "left"
        env.steps += 1
        env.arms["right"].xyz[1] += .01
        env.arms["left"].xyz[1] += active_delta
        return env.steps >= env.max_steps

    env.step = encoder_step
    with patch.object(motion_eval, "perf_counter", side_effect=lambda: 1 + .025 * env.steps):
        raw = adaptive.measured(env, obs, model, max_plans=1)
    assert raw["first_move_ms"] is not None and raw["steps"] == 2
    if active_delta * 2 < .001:
        assert raw["first_motion_ms"] is raw["motion"] is None
    else:
        assert raw["first_motion_ms"] == pytest.approx(50.)
        motion = raw["motion"]
        assert motion["step"] == 2 and motion["arm"] == "left"
        assert motion["displacement_m"] == pytest.approx(.0012)
        np.testing.assert_allclose(motion["origin"], obs.arms["left"].xyz)
        np.testing.assert_allclose(motion["xyz"], env.arms["left"].xyz)


def test_worker_crash_propagates_and_restores_generic_controller():
    original = control.Servo
    obs, model = scene(), Mock()
    model.predict.side_effect = RuntimeError("worker failed")
    with pytest.raises(RuntimeError, match="worker failed"):
        adaptive.measured(ArmStub(obs), obs, model, max_plans=1)
    assert control.Servo is original


def test_worker_planning_error_is_logged_but_never_counted_as_motion():
    obs, model = scene(), Mock()
    model.predict.side_effect = PlanningError("model box rejected")
    env = ArmStub(obs)
    raw = adaptive.measured(env, obs, model, max_plans=2)
    assert model.predict.call_count == 2
    assert all(p["at_step"] == 0 and p["rejected"] == "model box rejected" for p in raw["plans"])
    assert raw["motion"] is raw["first_motion_ms"] is None
    assert raw["steps"] == 0 and raw["result"] == env.result.return_value


def test_late_rejection_keeps_real_approach_motion_without_contact():
    obs, model = cubes((48,)), Mock()
    env, advanced = ArmStub(obs), Event()
    step = env.step

    def notify_after_step(target):
        done = step(target)
        advanced.set()
        return done

    def bad_suffix(rgb, instruction, history, trace, source_ready):
        source_ready("lift", (125, 400, 255, 600))
        assert advanced.wait(timeout=3), "approach did not start while decoding"
        raise PlanningError("bad suffix")

    env.step = notify_after_step
    model.predict.side_effect = bad_suffix
    raw = adaptive.measured(env, obs, model, mode="stream", max_plans=1)
    assert raw["plans"][0]["rejected"] == "bad suffix"
    assert [move["phase"] for move in raw["moves"]] == ["approach"]
    assert raw["motion"]["displacement_m"] >= .001
    assert raw["first_motion_ms"] is not None
    assert not raw["result"]["success"]


def test_launch_restores_language_and_measurement_after_setup_error():
    before_roles, before_rollout = adaptive.qwen.roles, motion_eval.rollout

    def abort(args):
        assert args == ["--help"]
        assert adaptive.qwen.roles is adaptive.dojo_language.roles
        assert motion_eval.rollout is adaptive.measured
        raise RuntimeError("launch interrupted")

    with patch.object(adaptive.dojo_eval, "main", side_effect=abort), pytest.raises(RuntimeError, match="launch"):
        adaptive.main(["--help"])
    assert adaptive.qwen.roles is before_roles
    assert motion_eval.rollout is before_rollout
