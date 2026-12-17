"""Measure RoboTwin motion at every completed SAPIEN step and action return.

Use the normal RoboTwin run arguments. Duration samples are wall times, not
the nominal simulation timestep. No simulation steps are added or skipped.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from airdive import run
from airdive.adapters import robotwin
from scripts import motion_eval, twin_eval


def fingerprint():
    return sha256(Path(__file__).read_bytes()).hexdigest()


class _Scene:
    """Wrap only the active task's scene while a native action is in flight."""
    def __init__(self, scene, tick):
        self._source = scene
        self._tick = tick

    def __getattr__(self, name):
        return getattr(self._source, name)

    def step(self, *args, **kwargs):
        result = self._source.step(*args, **kwargs)
        self._tick(perf_counter())
        return result


class Ticks:
    """Use the same start instant, commanded arm and pinch point as Measured."""
    def __init__(self):
        self.times = []
        self.commands = []
        self.motion = None
        self.peak = 0.
        self.sim_dt = None

    def watch(self, measured, arm, now):
        ms = 1000*(now-measured.start)
        self.times.append(ms)
        if self.motion is not None:
            return
        # Only the controlled wrist is sampled. Never use a drive target,
        # a desired trajectory position, or the motion of the passive arm.
        task = measured.env._env
        actual = robotwin._pinch(task.get_arm_pose(arm))
        origin = measured.origin[arm]
        delta = float(np.linalg.norm(actual-origin))
        if not np.isfinite(delta):
            raise ValueError("Invalid RoboTwin wrist measurement")
        if delta >= .001:
            self.motion = dict(ms=ms, arm=arm, step=int(task.take_action_cnt),
                               tick=len(self.times), displacement_m=delta,
                               prior_max_m=self.peak, origin=origin.tolist(),
                               xyz=actual.tolist())
        self.peak = max(self.peak, delta)

    @contextmanager
    def measure(self):
        """Scope the extra sensor to one rollout, including generic fallback."""
        original = motion_eval.Measured
        ticks = self

        class Measured(original):
            def step(self, target):
                task = self.env._env
                scene = task.scene
                if not ticks.commands:
                    get_dt = getattr(scene, "get_timestep", None)
                    dt = get_dt() if callable(get_dt) else getattr(scene, "timestep", None)
                    ticks.sim_dt = float(dt) if dt is not None else None
                before = len(ticks.times)
                entered = 1000*(perf_counter()-self.start)
                task.scene = _Scene(scene, lambda t: ticks.watch(self, target.arm, t))
                try:
                    finished = super().step(target)
                finally:
                    task.scene = scene
                if len(ticks.times) == before:
                    raise RuntimeError("RoboTwin EE command returned without a physics tick")
                ticks.commands.append(dict(step=self.env.steps, arm=target.arm,
                                           start_ms=entered, first_tick=before+1,
                                           last_tick=len(ticks.times),
                                           end_ms=1000*(perf_counter()-self.start)))
                return finished

        try:
            motion_eval.Measured = Measured
            yield
        finally:
            motion_eval.Measured = original

    def attach(self, record):
        if len(self.commands) != record["steps"]:
            raise RuntimeError("Incomplete RoboTwin command coverage")
        old = record["first_motion_ms"]
        if old is not None and (not self.motion or self.motion["ms"] > old):
            raise RuntimeError("Action boundary detected motion before physics")
        # Include command-boundary stalls and re-planning. The first tick
        # measures startup and does not have a preceding control interval.
        periods = np.diff(self.times)
        if len(periods) and (not np.isfinite(periods).all() or periods.min() <= 0):
            raise RuntimeError("Non-monotone physics tick times")
        record.update(
            tick_sha=fingerprint(),
            measurement_source="SAPIEN scene.step return, commanded-arm measured pinch, >=1 mm",
            motion=self.motion, first_motion_ms=self.motion["ms"] if self.motion else None,
            command_motion=record["motion"], command_motion_ms=old,
            tick_count=len(self.times), tick_times_ms=self.times, tick_commands=self.commands,
            sim_timestep_s=self.sim_dt,
            tick_period_p99_ms=float(np.percentile(periods, 99)) if len(periods) else None,
            control_hz=float(1000/periods.mean()) if len(periods) else None)
        return record


def rollout(env, obs, *args, **kwargs):
    from scripts import twin_table

    ticks = Ticks()
    with ticks.measure():
        record = twin_table.rollout(env, obs, *args, **kwargs)
    return ticks.attach(record)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    robotwin._action = twin_eval.action
    run.rollout = rollout
    run.main()
