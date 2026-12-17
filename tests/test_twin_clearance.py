"""Paired, offline actuator traces. No simulator or task labels are used."""
import math
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive import control
from airdive.adapters import robotwin
from airdive.api import Arm, Camera, Observation, Target
from airdive.planner import Plan, PlanningError
from scripts import twin_eval, twin_retry, twin_clearance


class Hand:
    trajectory_actions = True

    def __init__(self, response="blocked", budget=40, opening=1., height=.94):
        self.response = response
        self.arms = {side: Arm(np.array([x, 0., height]), opening)
                     for side, x in (("left", -.3), ("right", .3))}
        self.steps, self.max_steps = 0, budget
        self.commands = []
        self._env = NS(take_action_cnt=0, get_arm_pose=self.pose,
                       scene=NS(step=lambda: None, timestep=.004))

    def pose(self, arm):
        p = self.arms[arm].xyz
        return [*p[:2], p[2] + robotwin._PAD, math.sqrt(.5), 0., math.sqrt(.5), 0.]

    def proprio(self):
        return self.arms

    def step(self, cmd):
        assert self.steps < self.max_steps
        self.commands.append(cmd)
        self.steps += 1
        self._env.take_action_cnt = self.steps
        if self.response == "nominal" or (self.response == "incline" and isinstance(cmd, twin_eval.Reach)):
            self.arms[cmd.arm] = Arm(cmd.xyz.copy(), cmd.opening)
        elif self.response == "drift":
            self.arms[cmd.arm].xyz[0] += .002
        self._env.scene.step()
        return self.steps >= self.max_steps

    def result(self):
        return {"success": False}


def move(servo, phase="approach", goal=(-.13, .0, .94), opening=1., yaw=.0):
    try:
        servo.move("left", goal, opening, yaw, phase)
    except PlanningError:
        return False
    return True


def early(env):
    return twin_clearance.ClearanceServo(env, perf_counter(), [], table_z=.74)


@pytest.mark.parametrize("phase,goal", [
    ("approach", (-.13, .0, .94)),
    ("clear", (-.30, .0, 1.10)),
])
def test_paired_command_for_obstruction(phase, goal):
    traces = []
    for cls in (twin_retry.RetryServo, twin_clearance.ClearanceServo):
        env = Hand("incline")
        servo = early(env) if cls is twin_clearance.ClearanceServo else cls(env, perf_counter(), [])
        assert move(servo, phase, goal) or move(servo, phase, goal)
        traces.append(env.commands)
    assert [len(t) for t in traces] == [10, 3]
    for trace in traces:
        assert all(type(cmd) is Target for cmd in trace[:-1])
        assert isinstance(trace[-1], twin_eval.Reach)
        np.testing.assert_allclose(trace[-1].xyz, goal)
        assert trace[-1].lean == pytest.approx(twin_retry.LEAN)
        assert trace[-1].direction == pytest.approx(.0)
        assert trace[-1].opening == 1.


def test_permanently_blocked_pose_stops_and_repeated_pose_is_skipped():
    env = Hand()
    servo = early(env)
    assert not move(servo)
    assert env.steps == 4 and servo.log[-1]["blocked"]
    assert not move(servo) and env.steps == 4
    assert not move(servo, yaw=.2) and env.steps == 12
    assert len([c for c in env.commands if isinstance(c, twin_eval.Reach)]) == 1
    assert sum(m["steps"] for m in servo.log) == env.steps


@pytest.mark.parametrize("budget", [1, 2, 3, 4])
def test_end_at_budget(budget):
    env = Hand(budget=budget)
    servo = early(env)
    move(servo)
    assert servo.done and env.steps == budget
    assert servo.adjusted == (budget >= 3)


@pytest.mark.parametrize("case", ["ordinary", "contact", "closed", "low", "drift", "low_goal"])
def test_no_adjustment_without_stationary_open_hand_and_clearance(case):
    env = Hand(response={"ordinary": "nominal", "drift": "drift"}.get(case, "blocked"),
               height=.77 if case == "low" else .94, opening=.6 if case == "closed" else 1.)
    servo = early(env)
    move(servo, phase="grasp" if case == "contact" else "approach",
         goal=(-.1, .0, .77 if case == "low_goal" else .94))
    assert not servo.adjusted
    assert all(type(c) is Target for c in env.commands)
    assert env.steps == (1 if case == "ordinary" else 8)


def test_first_motion_uses_actual_physics_tick_and_no_success_override():
    env = Hand("incline", budget=3)
    rgb = np.full((80, 120, 3), 110, np.uint8)
    depth = np.ones((80, 120), dtype=float)
    depth[33:47, 27:39] -= .04
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.7
    camera = Camera(rgb, depth, np.array([[250.,0.,60.], [0.,250.,40.], [0.,0.,1.]]), pose)
    obs = Observation("Move the object closer.", camera, env.arms.copy(), .7)
    box = (210,380,350,620)

    def predict(rgb, instruction, history, trace, source_ready):
        source_ready("lift", box)
        return Plan("lift", box, box)

    original = control.Servo, robotwin._action
    record = twin_clearance.rollout(env, obs, NS(predict=predict), max_plans=1)
    assert record["result"]["success"] is False
    assert record["motion"]["tick"] == 3 and record["tilted_approaches"] == 1
    assert record["first_motion_ms"] == record["tick_times_ms"][2]
    assert len(record["tick_commands"]) == record["steps"] == 3
    assert original == (control.Servo, robotwin._action)
