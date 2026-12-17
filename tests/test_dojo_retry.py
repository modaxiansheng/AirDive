"""Contact recovery scenarios with a bounded, deterministic dummy arm."""
from types import SimpleNamespace

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.geometry import Contact
from airdive.planner import PlanningError
from scripts import dojo_retry
from scripts.dojo_adaptive import pinch


def camera_scene():
    rgb = np.full((120, 180, 3), 130, np.uint8)
    k = np.array([[510., 0., 90.], [0., 510., 60.], [0., 0., 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.70
    camera = Camera(rgb, np.ones((120, 180)), k, pose)
    camera.depth[49:72, 56:125] = .967
    return Observation("Pick up the item.", camera, {}, .7)


def test_retry_chooses_another_supported_cross_section():
    obs = camera_scene()
    box = (0, 0, 1000, 1000)
    first = pinch(obs, box)
    other = dojo_retry.second_contact(obs, box, first)
    assert .009 < other.span < .071
    assert .009 < np.linalg.norm(other.xyz[:2]-first.xyz[:2]) < .06
    assert .70 < other.xyz[2] < .733
    obs.camera.depth.fill(0.)
    with pytest.raises(PlanningError):
        dojo_retry.second_contact(obs, box, first)


class Servo:
    def __init__(self, gap, stop=None):
        self.gap = gap
        self.stop = stop
        self.done = False
        self.moves = []
        self.state = Arm(np.array([0., 0., .88]), 1.)
        self.env = SimpleNamespace(proprio=lambda: {"hand": self.state},
                                   events=[], rest={"hand": np.array([.22, -.15, .86])})

    def move(self, arm, pos, opening, yaw, phase, **kwargs):
        assert not self.done
        self.moves.append(phase)
        self.state = Arm(pos, max(opening, self.gap))
        self.done = phase == self.stop


@pytest.mark.parametrize("gap", [0., .47])
def test_recovery_opens_and_clears_before_requesting_a_new_frame(gap):
    servo = Servo(gap)
    c = Contact(np.array([0., 0., .72]), .74, 0., .042)
    dojo_retry.lift(servo, ("hand", c, .83))
    assert servo.moves[-3:] == ["open", "retract", "clear"]
    assert ("settle" in servo.moves) == (gap > 0)
    assert ("set_down" in servo.moves) == (gap > 0)
    assert servo.env.events[0]["held"] == (gap > 0)


def test_native_termination_prevents_retry_or_extra_release():
    servo = Servo(.4, "lift")
    c = Contact(np.array([0., 0., .72]), .74, 0., .042)
    dojo_retry.lift(servo, ("hand", c, .83))
    assert servo.moves == ["lower", "grasp", "lift"]
    assert not servo.env.events
