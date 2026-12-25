"""Preserve the X5 client's public gripper scale for fixed-program execution."""
import math
from .bridge import NativeBridge


def with_client_grips(observation, record):
    state = observation["state"].copy()
    for arm in ("left", "right"):
        aperture = record[arm]["native_target"]
        if type(aperture) not in (int, float) or not math.isfinite(aperture) or not 0 <= aperture <= 1:
            raise ValueError("Missing or invalid client gripper state")
        state[arm + "_ee_joint_state"] = [aperture]
    return dict(observation, state=state)


class PublishedBridge(NativeBridge):
    """Only the fixed program sees the original normalized X5 client values.

    NativeBridge still records the independent finger encoder and preserves
    every action, terminal verdict and budget check. No width thresholds change.
    """
    def _observe(self):
        observation = super()._observe()
        record = self.opening_log[-1]
        if record["step"] != self._adapter.steps:
            raise RuntimeError("Stale gripper record")
        return with_client_grips(observation, record)

    def opening_report(self):
        return dict(super().opening_report(), feedback="client_ee_joint_state")
