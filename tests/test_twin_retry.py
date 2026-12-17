"""Offline command traces for the optional RoboTwin retry, with no simulator."""
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive import control
from airdive.adapters import robotwin
from airdive.api import Arm, Camera, Observation, Target
from airdive.planner import Plan, PlanningError
from scripts import twin_eval, twin_retry as retry


GOAL = np.array([-.13, 0., .94])


class Trace:
    trajectory_actions = True

    def __init__(self, budget=40, response="reach"):
        self.arms = {name: Arm(np.array([x, 0., .94]), 1.)
                     for name, x in (("left", -.30), ("right", .30))}
        self.steps, self.max_steps = 0, budget
        self.commands = []
        self.response = response
        self._env = NS(get_arm_pose=self.pose, take_action_cnt=0,
                       scene=NS(step=lambda: None, timestep=.004))

    def pose(self, arm):
        tcp = self.arms[arm].xyz
        return [*tcp[:2], tcp[2] + robotwin._PAD, math.sqrt(.5), 0., math.sqrt(.5), 0.]

    def proprio(self):
        return self.arms

    def step(self, cmd):
        assert self.steps < self.max_steps
        self.commands.append(cmd)
        self.steps += 1
        self._env.take_action_cnt = self.steps
        tilted = isinstance(cmd, twin_eval.Reach)
        if (tilted and self.response in ("reach", "stop")) or (
                self.steps > 8 and self.response == "unstuck"):
            self.arms[cmd.arm] = Arm(cmd.xyz.copy(), cmd.opening)
        self._env.scene.step()
        return self.steps >= self.max_steps or (tilted and self.response == "stop")

    def result(self):
        return dict(success=False)


def first(env, phase="approach", target=GOAL):
    servo = retry.RetryServo(env, perf_counter(), [])
    with pytest.raises(PlanningError, match="stalled"):
        servo.move("left", target, 1., .0, phase)
    assert env.steps == 8 and not any(isinstance(c, twin_eval.Reach) for c in env.commands)
    return servo


@pytest.mark.parametrize("phase,target", [
    ("approach", GOAL), ("clear", np.array([-.30, 0., 1.05])),
])
def test_repeated_open_waypoint_gets_one_inclination_with_unchanged_pinch(phase, target):
    env = Trace()
    servo = first(env, phase, target)
    servo.move("left", target, 1., 0., phase)
    adjusted = [c for c in env.commands if isinstance(c, twin_eval.Reach)]
    assert len(adjusted) == 1 and env.steps == 10
    cmd = adjusted[0]
    assert cmd.lean == pytest.approx(.27) and cmd.direction == pytest.approx(0.)
    assert servo.log[-1]["tilted_step"] == 10
    poses = {k: env.pose(k) for k in env.arms}
    openings = {"left": 1., "right": .15}
    upright = robotwin._action(cmd, poses, openings).reshape(2, 8)
    tilted = twin_eval.action(cmd, poses, openings).reshape(2, 8)
    np.testing.assert_allclose(robotwin._pinch(upright[0]), robotwin._pinch(tilted[0]))
    np.testing.assert_allclose(upright[1], tilted[1])
    angle = 2 * np.arccos(abs(upright[0, 3:7] @ tilted[0, 3:7]))
    assert angle == pytest.approx(.27)


def test_repeated_stall_ends_after_single_adjustment_without_fake_success():
    env = Trace(response="blocked")
    servo = first(env)
    with pytest.raises(PlanningError, match="retry stalled"):
        servo.move("left", GOAL, 1., 0., "approach")
    assert not servo.done and env.steps == 10
    assert servo.log[-1]["error_m"] > .045
    assert sum(x["steps"] for x in servo.log) == env.steps
    for _ in range(2):
        with pytest.raises(PlanningError):
            servo.move("left", GOAL, 1., .0, "approach")
    assert sum(isinstance(cmd, twin_eval.Reach) for cmd in env.commands) == 1


@pytest.mark.parametrize("budget", [9, 10])
def test_native_budget_wins_even_when_blocked(budget):
    env = Trace(budget, "blocked")
    servo = first(env)
    servo.move("left", GOAL, 1., .0, "approach")
    assert env.steps == budget and servo.done
    assert servo.adjusted == (budget == 10)


def test_successful_nominal_retry_keeps_original_orientation():
    env = Trace(response="unstuck")
    servo = first(env)
    servo.move("left", GOAL, 1., .0, "approach")
    assert env.steps == 9 and not servo.adjusted
    assert type(env.commands[-1]) is Target


@pytest.mark.parametrize("change", ["arm", "phase", "grip", "yaw", "target", "measured", "opening"])
def test_other_waypoints_and_contact_phases_do_not_trigger(change):
    env = Trace(response="blocked")
    servo = first(env)
    hand = env.arms["left"]
    cmd = Target("left", GOAL.copy(), 1., 0.)
    phase = "approach"
    if change == "arm":
        cmd.arm = "right"
    if change == "phase":
        phase = "press"
    if change == "grip":
        cmd.opening = 0.
    if change == "yaw":
        cmd.yaw += .3
    if change == "target":
        cmd.xyz[1] += .002
    if change == "measured":
        hand.xyz[0] += .002
    if change == "opening":
        hand.opening = .3
    assert not retry.repeated(servo.log[-1], env.steps, cmd, phase, hand)


def test_full_generic_timing_path_preserves_native_verdict_and_restores_hooks():
    env = Trace(response="stop")
    rgb = np.full((80, 120, 3), 110, np.uint8)
    depth = np.ones((80, 120), dtype=float)
    depth[33:47, 27:39] -= .04
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    camera = Camera(rgb, depth, np.array([[250.,0.,60.], [0.,250.,40.], [0.,0.,1.]]), pose)
    obs = Observation("Move the object closer.", camera, env.arms.copy(), .7)
    env.observe = lambda: obs
    box = (210, 380, 350, 620)

    def predict(rgb, instruction, history, trace, source_ready):
        source_ready("lift", box)
        return Plan("lift", box, box)

    old_servo, old_action = control.Servo, robotwin._action
    record = retry.rollout(env, obs, NS(predict=predict), max_plans=2)
    assert record["result"]["success"] is False
    assert record["recovery_route"] == "fallback" and record["retry_adjustments"] == 1
    assert record["steps"] == record["tick_count"] == len(record["tick_commands"]) == 10
    assert record["motion"]["tick"] == 10
    assert record["retry_sha"] == sha256(Path(retry.__file__).read_bytes()).hexdigest()
    assert control.Servo is old_servo and robotwin._action is old_action
