"""Synthetic camera and closed-loop stroke checks. No model or Isaac installation."""
from time import perf_counter

import cv2
import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.control import Servo
from scripts.dojo_buttons import _read_card, button_sequence, execute_buttons


ENTER = ("Press the two red buttons the required number of times according to the "
         "number cards, then press the blue button to confirm.")


def card(digit):
    rgb = np.full((48, 48, 3), [230, 202, 165], np.uint8)
    if digit is not None:
        cv2.putText(rgb, str(digit), (13, 36), cv2.FONT_HERSHEY_DUPLEX,
                    1.1, (25, 25, 25), 2)
    return rgb


def scene(digits=(3, 7), centres=(65, 173, 282)):
    rgb = np.full((190, 350, 3), 135, np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    intrinsics = np.array([[540., 0, 175.], [0, 540., 95.], [0, 0, 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.72
    for index, x in enumerate(centres):
        if index < len(digits):
            region = np.s_[33:81, x-24:x+24]
            rgb[region] = card(digits[index])
            depth[region] = np.linspace(.923, .995, 48)[:, None]
        colour = (235, 90, 45) if index < 2 else (30, 35, 240)
        cv2.circle(rgb, (x, 128), 16, colour, -1)
        cv2.circle(depth, (x, 128), 16, .964, -1)
    arms = {name: Arm(np.array([x, -.23, .91]), 1.)
            for name, x in (("left", -.31), ("right", .31))}
    return Observation(ENTER, Camera(rgb, depth, intrinsics, pose), arms, .72)


@pytest.mark.parametrize("digit", range(10))
def test_ocr_survives_colour_noise_and_speckles(digit):
    rng = np.random.default_rng(13)
    rgb = card(digit)
    rgb = np.clip(rgb + rng.normal(0, 20, rgb.shape), 0, 255).astype(np.uint8)
    noise = rng.random(rgb.shape[:2])
    rgb[noise < .05] = 0
    rgb[noise > .96] = 255
    assert _read_card(rgb) == digit


def test_read_from_left_to_right_with_confirm_button_on_left():
    obs = scene((8, 2), (278, 173, 66))
    actions = button_sequence(obs, [])
    assert [(s.colour, s.count) for s in actions] == [
        ("red", 2), ("red", 8), ("blue", 1)]
    assert [a.xyz[0] for a in actions] == pytest.approx(
        [(x - 175) * .964 / 540 for x in (173, 278, 66)], abs=.002)
    assert all(abs(a.xyz[2] - .756) < .001 for a in actions)
    assert not button_sequence(obs, ["previous press"])


def test_explicit_confirmation_after_each_entry():
    obs = scene((3, 5))
    obs.instruction = obs.instruction.replace("to confirm", "to confirm after each entry")
    assert [(b.colour, b.count) for b in button_sequence(obs, [])] == [
        ("red", 3), ("blue", 1), ("red", 5), ("blue", 1)]


def test_defer_on_unreadable_cards_missing_button_and_invalid_depth():
    assert not button_sequence(scene((2, None)), [])
    obs = scene()
    obs.camera.depth[:, 235:] = np.nan
    assert not button_sequence(obs, [])
    obs.camera.depth[:] = np.nan
    assert not button_sequence(obs, [])
    obs = scene()
    obs.instruction = "Pick up the red button."
    assert not button_sequence(obs, [])
    obs.instruction = "Press the red button."
    assert not button_sequence(obs, [])
    obs.instruction = "Tap the blue button."
    assert [s.colour for s in button_sequence(obs, [])] == ["blue"]


class SimulatedHand:
    def __init__(self, obs, budget):
        self.positions = dict(obs.arms)
        self.steps, self.max_steps = 0, budget

    def proprio(self):
        return self.positions

    def step(self, target):
        assert self.steps < self.max_steps
        start = self.positions[target.arm].xyz
        gap = target.xyz - start
        step = min(1., .024 / max(1e-8, np.linalg.norm(gap)))
        self.positions[target.arm] = Arm(start + gap * step, target.opening)
        self.steps += 1
        return self.steps >= self.max_steps


def test_each_stroke_has_recovery_and_respects_native_clock():
    obs = scene((9, 9))
    actions = button_sequence(obs, [])
    env = SimulatedHand(obs, 700)
    moves = []
    execute_buttons(Servo(env, perf_counter(), moves), obs, actions)
    assert sum(m["steps"] for m in moves) == env.steps < env.max_steps
    strokes = [m for m in moves if m["phase"] in ("press", "unpress")]
    assert [s["phase"] for s in strokes] == ["press", "unpress"]*19
    assert all(m["opening"] == 0 for m in strokes)
    for press, retreat in zip(strokes[::2], strokes[1::2]):
        assert obs.table_z < press["actual"][2] < .756 < retreat["actual"][2]
        assert press["arm"] == retreat["arm"]
    short = SimulatedHand(obs, 9)
    execute_buttons(Servo(short, perf_counter(), []), obs, actions)
    assert short.steps == 9


def test_number_study_uses_one_confirmation_per_entry():
    from scripts import dojo_number
    from scripts import dojo_buttons
    obs = scene((3, 7))
    sequence = dojo_number.button_sequence(obs, [])
    assert [(x.colour, x.count) for x in sequence] == [
        ('red', 3), ('blue', 1), ('red', 7), ('blue', 1)]
    assert [(x.colour, x.count) for x in dojo_number.button_sequence(scene((0, 7)), [])] == [
        ('blue', 1), ('red', 7), ('blue', 1)]
    assert [x.colour for x in dojo_buttons.button_sequence(obs, [])] == ['red', 'red', 'blue']
    with pytest.raises(SystemExit) as err:
        dojo_number.main(['--help'])
    assert err.value.code == 0
    assert dojo_buttons.button_sequence is button_sequence
    assert dojo_buttons.execute_buttons is execute_buttons


def test_number_study_stops_after_hover_drift():
    from types import SimpleNamespace
    from scripts.dojo_number import button_sequence as plan, execute
    obs = scene()
    phases = []
    env = SimpleNamespace(events=[], proprio=lambda: obs.arms)
    servo = SimpleNamespace(done=False, env=env,
                            move=lambda *a, **k: phases.append(a[4]))
    execute(servo, obs, plan(obs, []))
    assert phases == ['approach', 'prepare', 'hover', 'retract']
    assert env.events[-1]['stop'] == 'uncertain hover'


def test_number_study_accounting():
    from scripts import number_report as report
    rows = report.table('dojo-number')
    assert report.check(rows) == (132, 150)
    with pytest.raises(ValueError):
        report.check([rows[1], *rows[1:]])
    with pytest.raises(ValueError):
        report.check([dict(rows[0], home_reached='1'), *rows[1:]])


def test_number_study_contact_and_release():
    from scripts.dojo_number import button_sequence as plan, execute
    obs = scene((3, 7))
    hand = SimulatedHand(obs, 700)
    hand.events = []
    actions = plan(obs, [])
    moves = []
    execute(Servo(hand, perf_counter(), moves), obs, actions)
    assert sum(x['steps'] for x in moves) == hand.steps < 700
    assert sum(x['phase'] == 'unpress' for x in moves) == 12
    assert len(hand.events) == 12 and all('returned' in x for x in hand.events)
    short = SimulatedHand(obs, 9)
    short.events = []
    execute(Servo(short, perf_counter(), []), obs, actions)
    assert short.steps == 9
