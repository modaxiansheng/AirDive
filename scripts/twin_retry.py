"""Opt-in RoboTwin generic controller with one bounded wrist retry.

Use the same arguments as scripts.twin_recovery and a fresh output directory.
No change to the first attempt, specialized controllers or native step limit.
"""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from airdive import control, run
from airdive.adapters import robotwin
from airdive.api import Target
from airdive.planner import PlanningError
from scripts import twin_eval as twin, twin_recovery


LEAN = .27  # one increment of the existing RoboTwin feedback controller


def repeated(last, step, target, phase, hand):
    """Test for the same open-hand waypoint immediately after a stalled attempt."""
    return (phase in ("approach", "clear") and last["phase"] == phase
            and last["arm"] == target.arm and last["opening"] == target.opening == 1.
            and last["steps"] == 8 and last["at_step"] + last["steps"] == step
            and last["error_m"] > .045 and hand.opening >= .90
            and math.dist(hand.xyz, last["actual"]) < .001
            and math.dist(target.xyz, last["xyz"]) < .001
            and abs(math.remainder(target.yaw - last["yaw"], math.pi)) < .05)


def direction(target, arms):
    """For vertical clearance, incline toward the space between the two hands."""
    here = arms[target.arm].xyz[:2]
    delta = target.xyz[:2] - here
    if np.linalg.norm(delta) < .01:
        other = arms.get("right" if target.arm == "left" else "left")
        if other is None or np.linalg.norm(other.xyz[:2] - here) < .16:
            return None
        delta = other.xyz[:2] - here
    return float(np.arctan2(delta[1], delta[0]))


class RetryServo(control.Servo):
    def __init__(self, env, started, log):
        super().__init__(env, started, log)
        self.adjusted = False

    def move(self, arm, xyz, opening, yaw, phase, *, dwell=0, tolerance=.008, limit=36):
        if self.done:
            return
        eligible = (self.log and not self.adjusted and getattr(self.env, "trajectory_actions", False)
                    and self.env.steps < self.env.max_steps and limit >= 2
                    and phase in ("approach", "clear") and opening == 1.)
        if eligible:
            goal = Target(arm, np.asarray(xyz, dtype=float), float(opening), float(yaw))
            arms = self.env.proprio()
            state = arms[arm]
            if (np.isfinite([*xyz, yaw, opening]).all()
                    and np.linalg.norm(state.xyz - goal.xyz) <= .95
                    and repeated(self.log[-1], self.env.steps, goal, phase, state)):
                return self._retry(goal, phase, state, tolerance, min(limit, 8))
        return super().move(arm, xyz, opening, yaw, phase,
                            dwell=dwell, tolerance=tolerance, limit=limit)

    def _retry(self, goal, phase, state, tolerance, limit):
        env, arm = self.env, goal.arm
        start = env.steps
        entry = dict(phase=phase, arm=arm, xyz=goal.xyz.tolist(), opening=goal.opening,
                     yaw=goal.yaw, at_step=start, start_ms=(perf_counter()-self.start)*1000,
                     repeated_waypoint=True)
        self.log.append(entry)
        error = float(np.linalg.norm(state.xyz-goal.xyz))
        change = False
        for _ in range(limit):
            if env.steps >= env.max_steps:
                self.done = True
                break
            before = env.steps
            command = goal
            if change:
                heading = direction(goal, env.proprio())
                if heading is None or not math.isfinite(heading) or state.opening < .90:
                    break
                command = twin.Reach(arm, goal.xyz, goal.opening, goal.yaw, LEAN, heading)
                entry.update(tilted_step=before+1, lean=LEAN, direction=heading)
                self.adjusted = True
                change = False
            self.done = env.step(command)
            if env.steps != before+1 or env.steps > env.max_steps:
                raise RuntimeError("Expected exactly one native RoboTwin action")
            state = env.proprio()[arm]
            previous, error = error, float(np.linalg.norm(state.xyz-goal.xyz))
            if not math.isfinite(error):
                raise RuntimeError("Invalid measured wrist position")
            if self.done or error <= tolerance:
                break
            # Confirm the repeated stall with one upright command. Do not
            # spend the rest of the move resending an ineffective posture.
            if previous - error < .001:
                if self.adjusted:
                    break
                change = True
        entry.update(steps=env.steps-start, actual=state.xyz.tolist(),
                     aperture=float(state.opening), error_m=error,
                     end_ms=(perf_counter()-self.start)*1000)
        if not self.done and error > tolerance:
            raise PlanningError(f"{phase} retry stalled, error {error:.3f} m")


def rollout(env, obs, *args, **kwargs):
    with patch.object(control, "Servo", RetryServo), patch.object(robotwin, "_action", twin.action):
        record = twin_recovery.rollout(env, obs, *args, **kwargs)
    record["retry_sha"] = sha256(Path(__file__).read_bytes()).hexdigest()
    record["retry_adjustments"] = sum("tilted_step" in move for move in record["moves"])
    return record


def main():
    cv2.setNumThreads(1)
    with patch.object(run, "rollout", rollout):
        run.main()


if __name__ == "__main__":
    main()
