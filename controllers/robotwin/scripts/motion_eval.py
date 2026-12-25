"""Measure end-effector displacement at the generic adapter's action boundary."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from airdive import run, control


class Measured:
    """The timestamp includes the entire first native action, even for trajectories."""
    def __init__(self, env, arms):
        self.env = env
        self.origin = {arm: state.xyz.copy() for arm, state in arms.items()}
        self.measurement = None
        self.start = perf_counter()

    def __getattr__(self, key):
        return getattr(self.env, key)

    def step(self, target):
        finished = self.env.step(target)
        if self.measurement is None:
            arm = target.arm
            actual = self.env.proprio()[arm].xyz
            delta = float(np.linalg.norm(actual - self.origin[arm]))
            if delta >= .001:
                self.measurement = dict(ms=1000*(perf_counter()-self.start), arm=arm,
                                        step=self.env.steps, displacement_m=delta,
                                        origin=self.origin[arm].tolist(), xyz=actual.tolist())
        return finished


def rollout(env, obs, *args, **kwargs):
    tracked = Measured(env, obs.arms)
    data = control.rollout(tracked, obs, *args, **kwargs)
    data["motion"] = tracked.measurement
    data["first_motion_ms"] = tracked.measurement["ms"] if tracked.measurement else None
    data["measurement_sha"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return data


if __name__ == "__main__":
    run.rollout = rollout
    run.main()
