"""Optional early recovery for a motionless open hand in RoboTwin.

Use scripts.twin_recovery arguments in a new output directory. The target
position and pinch point stay fixed during the single inclined command.
"""
from functools import partial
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
from scripts import twin_eval as twin, twin_recovery, twin_retry


class ClearanceServo(control.Servo):
    def __init__(self, env, started, log, *, table_z):
        super().__init__(env, started, log)
        self.floor = table_z + .07
        self.adjusted = False
        self.blocked = None

    def move(self, arm, xyz, opening, yaw, phase, *, dwell=0, tolerance=.008, limit=36):
        if self.done:
            return
        if (not getattr(self.env, "trajectory_actions", False) or opening != 1.
                or phase not in ("clear", "approach") or dwell or limit < 3
                or not xyz[2] >= self.floor):
            return super().move(arm, xyz, opening, yaw, phase,
                                dwell=dwell, tolerance=tolerance, limit=limit)
        env = self.env
        goal = Target(arm, np.asarray(xyz, dtype=float).copy(), float(opening), float(yaw))
        state = env.proprio()[arm]
        error = math.dist(state.xyz, goal.xyz)
        if not np.isfinite([error, yaw]).all() or error > .95:
            raise PlanningError("rejected unreachable or non-finite waypoint")
        if self.blocked is not None:
            previous = self.blocked
            if (self.log[-1] is previous and previous["arm"] == arm
                    and previous["phase"] == phase and state.opening >= .90
                    and math.dist(state.xyz, previous["actual"]) < .001
                    and math.dist(goal.xyz, previous["xyz"]) < .001
                    and abs(math.remainder(yaw - previous["yaw"], math.pi)) < .05):
                raise PlanningError("unchanged approach after blocked wrist adjustment")
        start = env.steps
        entry = dict(phase=phase, arm=arm, xyz=goal.xyz.tolist(), opening=goal.opening,
                     yaw=goal.yaw, at_step=start, start_ms=(perf_counter()-self.start)*1000)
        self.log.append(entry)
        stalled = 0
        for _ in range(min(limit, 8)):
            if env.steps >= env.max_steps:
                self.done = True
                break
            before = env.steps
            previous = np.asarray(state.xyz, dtype=float).copy()
            command = goal
            if stalled >= 2 and not self.adjusted:
                heading = twin_retry.direction(goal, env.proprio())
                if heading is not None and math.isfinite(heading):
                    command = twin.Reach(arm, goal.xyz, 1., goal.yaw, twin_retry.LEAN, heading)
                    self.adjusted = True
                    entry.update(tilted_step=before+1, lean=twin_retry.LEAN, direction=heading)
                    stalled = 0
            self.done = env.step(command)
            if env.steps != before+1 or env.steps > env.max_steps:
                raise RuntimeError("Expected exactly one native action")
            state = env.proprio()[arm]
            error = math.dist(state.xyz, goal.xyz)
            if not math.isfinite(error):
                raise RuntimeError("Non-finite hand position")
            if self.done or error <= tolerance:
                break
            stationary = (error > .045 and state.opening >= .90 and state.xyz[2] >= self.floor
                          and math.dist(previous, state.xyz) < .001)
            stalled = stalled + 1 if stationary else 0
            if "tilted_step" in entry and stalled >= 2:
                self.blocked = entry
                entry["blocked"] = True
                break
        entry.update(steps=env.steps-start, actual=state.xyz.tolist(), aperture=float(state.opening),
                     error_m=error, end_ms=(perf_counter()-self.start)*1000)
        if not self.done and error > .045:
            raise PlanningError(f"{phase} stalled, error {error:.3f} m")


def rollout(env, obs, *args, **kwargs):
    factory = partial(ClearanceServo, table_z=obs.table_z)
    with patch.object(control, "Servo", factory), patch.object(robotwin, "_action", twin.action):
        result = twin_recovery.rollout(env, obs, *args, **kwargs)
    result["clearance_sha"] = sha256(Path(__file__).read_bytes()).hexdigest()
    result["retry_sha"] = sha256(Path(twin_retry.__file__).read_bytes()).hexdigest()
    result["tilted_approaches"] = sum("tilted_step" in m for m in result["moves"])
    return result


def main():
    cv2.setNumThreads(1)
    with patch.object(run, "rollout", rollout):
        run.main()


if __name__ == "__main__":
    main()
