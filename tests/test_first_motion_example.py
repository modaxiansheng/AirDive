"""The offline example mirrors the event definitions in the manuscript."""
from math import inf, nan
import pytest

from examples.first_motion import Response, Step, demo, first_motion


def test_wrong_coordinate_and_strict_deadline():
    assert demo() == Response(0.1, 0.31, 0.6, 3, 0)
    assert demo().before(5)
    assert not demo().before(0.6)


def test_missing_feedback_and_different_references():
    measurement = first_motion([0.8], [0.7], [0.01], [
        Step(1, 1.01, 1.2, [0.5], [0.7]),
        Step(2, 2.01, 2.2, [0.8], [0.5]),
    ])
    assert measurement == Response(1, 1.01)
    assert not measurement.before(5)
    assert first_motion([0.8], [0.7], [0.01], []) == Response()


def test_crossing_is_inclusive_and_uses_magnitude():
    step = Step(0, 0, 5, [0.001], [-0.001])
    result = first_motion([0], [0], [0.001], [step])
    assert result == Response(0, 0, 5, 1, 0)
    assert not result.before(5)


@pytest.mark.parametrize("step", [
    Step(0, 2, 1, [0], [0]),
    Step(0, 1, inf, [0], [0]),
    Step(0, 1, 2, [0], [nan]),
    Step(0, 1, 2, [0], []),
])
def test_reject_bad_records(step):
    with pytest.raises(ValueError):
        first_motion([0], [0], [0.001], [step])
