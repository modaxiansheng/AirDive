"""A small, simulator-independent first-motion detector for one episode.

Each Step contains a target and the observation returned by that same step.
The demo is synthetic. The paper's measured events live in reproduction/.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Step:
    dispatch_s: float
    change_check_s: float
    feedback_s: float
    command: Sequence[float]
    observation: Sequence[float]


@dataclass(frozen=True)
class Response:
    dispatch_s: float | None = None
    change_s: float | None = None
    feedback_s: float | None = None
    step: int | None = None
    coordinate: int | None = None

    def before(self, seconds: float) -> bool:
        return self.feedback_s is not None and self.feedback_s < seconds


def first_motion(reset_command: Sequence[float], reset_observation: Sequence[float],
                 thresholds: Sequence[float], steps: Iterable[Step]) -> Response:
    """Find the first simultaneous threshold crossing on the same coordinate.

    Inputs use seconds since warm session construction. Step numbers start at
    one and coordinate indices at zero. Supply separate command and observation
    references, particularly for the grippers. For a tie, report the first
    qualifying coordinate in the supplied order.
    """
    size = len(thresholds)

    def check_vector(v):
        if len(v) != size or not all(map(isfinite, v)):
            raise ValueError("A finite value is required for each coordinate")

    if not size or any(t <= 0 or not isfinite(t) for t in thresholds):
        raise ValueError("Each threshold must be finite and positive")
    check_vector(reset_command)
    check_vector(reset_observation)
    first_dispatch = first_change = None
    previous = 0.0
    for k, sample in enumerate(steps, start=1):
        check_vector(sample.command)
        check_vector(sample.observation)
        if not (previous <= sample.dispatch_s <= sample.change_check_s
                <= sample.feedback_s and isfinite(sample.feedback_s)):
            raise ValueError("Use monotonic times from one session")
        previous = sample.feedback_s
        if first_dispatch is None:
            first_dispatch = sample.dispatch_s
        for j, threshold in enumerate(thresholds):
            if abs(sample.command[j] - reset_command[j]) < threshold:
                continue
            if first_change is None:
                first_change = sample.change_check_s
            if abs(sample.observation[j] - reset_observation[j]) >= threshold:
                return Response(first_dispatch, first_change, sample.feedback_s, k, j)
    return Response(first_dispatch, first_change)


def demo() -> Response:
    """One joint (radians) and one gripper (normalized aperture)."""
    return first_motion(
        reset_command=(0.0, 0.8),
        reset_observation=(0.0, 0.7),
        thresholds=(0.001, 0.01),
        steps=[
            Step(0.10, 0.11, 0.20, (0.000, 0.8), (0.000, 0.70)),  # Hold
            Step(0.30, 0.31, 0.40, (0.004, 0.8), (0.000, 0.65)),  # Wrong coordinate
            Step(0.50, 0.51, 0.60, (0.004, 0.8), (0.003, 0.65)),  # Joint responds
        ],
    )


if __name__ == "__main__":
    response = demo()
    print(json.dumps({"synthetic": True, **asdict(response), "before_5s": response.before(5)}))
