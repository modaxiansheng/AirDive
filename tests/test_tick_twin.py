"""Toy trajectories exercise the two clock boundaries without SAPIEN."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive.adapters import robotwin
from scripts import motion_eval, tick_twin


class Scene:
    y = 0.

    def get_timestep(self):
        return .004

    def step(self):
        self.y = self.path.pop(0)
        return True

    def update_render(self):
        return True


class Task:
    take_action_cnt = 0

    def __init__(self):
        self.scene = Scene()

    def get_arm_pose(self, arm):
        # Simulate incidental movement on the arm that was not commanded.
        y = self.scene.y if arm == "right" else .02*self.take_action_cnt
        return [0., y, 0., 1., 0., 0., 0.]

    def take_action(self):
        self.take_action_cnt += 1
        while self.scene.path:
            assert self.scene.step()
            assert self.scene.update_render()


class Env:
    steps = 0

    def __init__(self):
        self._env = Task()

    def proprio(self):
        return {a: NS(xyz=robotwin._pinch(self._env.get_arm_pose(a))) for a in ("left", "right")}

    def step(self, target):
        self._env.take_action()
        self.steps += 1
        return False


@pytest.mark.parametrize("paths,tick,boundary", [
    ([[.0001, .0009, .0011, .0001], [.005]], 3, 2),
    ([[0., .001, 0.]], 2, None),
    ([[0.], [.0003, .0005]], None, None),
    ([], None, None),
    ([[.003]], 1, 1),
])
def test_motion_boundaries_and_raw_intervals(paths, tick, boundary):
    env = Env()
    scene, original = env._env.scene, motion_eval.Measured
    tracker = tick_twin.Ticks()
    with tracker.measure():
        m = motion_eval.Measured(env, env.proprio())
        for path in paths:
            scene.path = path.copy()
            m.step(NS(arm="right"))
            assert env._env.scene is scene
    assert motion_eval.Measured is original
    old_ms = m.measurement["ms"] if m.measurement else None
    record = tracker.attach(dict(steps=env.steps, motion=m.measurement, first_motion_ms=old_ms))
    assert record["tick_count"] == sum(map(len, paths))
    assert (record["motion"]["tick"] if record["motion"] else None) == tick
    assert (record["command_motion"]["step"] if record["command_motion"] else None) == boundary
    assert record["command_motion_ms"] == old_ms
    if tick:
        assert record["first_motion_ms"] == record["tick_times_ms"][tick-1]
        assert record["motion"]["prior_max_m"] < .001 <= record["motion"]["displacement_m"]
    else:
        assert record["first_motion_ms"] is None
    intervals = np.diff(record["tick_times_ms"])
    if len(intervals):
        assert record["tick_period_p99_ms"] == pytest.approx(np.percentile(intervals, 99))
        assert record["control_hz"] == pytest.approx(1000/intervals.mean())
    else:
        assert record["tick_period_p99_ms"] is record["control_hz"] is None
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("path,error", [([], RuntimeError), ([np.nan], ValueError)])
def test_instrumentation_restored_on_error(path, error):
    env = Env()
    scene, original = env._env.scene, motion_eval.Measured
    with pytest.raises(error), tick_twin.Ticks().measure():
        scene.path = path.copy()
        motion_eval.Measured(env, env.proprio()).step(NS(arm="right"))
    assert motion_eval.Measured is original
    assert env._env.scene is scene
