from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from airdive_fast import evaluate as fast, source
from airdive_v3 import bowls, compound, evaluate as v3, fixtures
from scripts import long_skills as skills


DUAL = "put the white mug on the left plate and put the yellow and white mug on the right plate"


def scene(monkeypatch, offset=(0., 0.)):
    shift = np.asarray(offset)
    origin = np.r_[shift + [.035, -.025], 1.12]
    obs = NS(table_z=.84, arms={"right": NS(xyz=origin)})
    servo = NS(done=False, env=object(), move=Mock())
    overhead = Mock(return_value=object())
    carry = Mock(return_value=True)
    monkeypatch.setattr(compound, "_carry", carry)
    monkeypatch.setattr(compound, "overhead", overhead)
    return obs, servo, overhead, carry


def check_first(prefix, move):
    _, xy, _, yaw, _, z, _ = move.args
    np.testing.assert_allclose(prefix.xyz, np.r_[xy, z])
    assert yaw == prefix.yaw


@pytest.mark.parametrize("shift", [(0., 0.), (.213, -.296)])
@pytest.mark.parametrize("language,side", [
    (DUAL, 1),
    ("put the yellow and white mug on the left plate and the white mug on the right plate", -1),
    ("put the white mug on the right plate and the yellow and white mug on the left plate", -1),
])
def test_two_cups_use_measured_rims_and_language(monkeypatch, shift, language, side):
    obs, servo, overhead, carry = scene(monkeypatch, shift)
    d = np.asarray(shift)
    white = NS(xy=d+[.02, .05], size=np.array([.075, .081]), h=.085, color=np.array([[180]*3]))
    yellow = NS(xy=d+[-.08, -.06], size=np.array([.10, .11]), h=.097, color=np.array([[180, 160, 20]]))
    plates = {s: NS(xy=d+[.21, s*.13], h=.02, size=np.array([.13, .14])) for s in (1, -1)}
    monkeypatch.setattr(compound, "_rims", lambda obs: [white, yellow])
    monkeypatch.setattr(compound, "_parts", lambda *_: plates.values())
    prefix = skills.propose(obs, language)
    overhead.assert_not_called()
    assert skills.Compound.handle(obs, servo, language)
    overhead.assert_called_once_with(servo.env, obs)
    first, second = carry.call_args_list
    check_first(prefix, first)
    assert (first.args[1][1]-yellow.xy[1])*side < 0
    assert second.args[5] > first.args[5]
    for move, mug, plate in [(first, yellow, plates[side]), (second, white, plates[-side])]:
        np.testing.assert_allclose(move.args[4]-move.args[1], plate.xy-mug.xy)
    servo.move.assert_called_once()
    np.testing.assert_array_equal(servo.move.call_args.args[1], obs.arms["right"].xyz)


def pot(xy):
    return NS(xy=np.asarray(xy), size=np.array([.012, .015]), h=.149,
              points=np.array([[0., -.05, 0.], [0., .042, 0.]]))


def test_two_lid_grasps_share_the_elevated_prefix(monkeypatch):
    obs, servo, overhead, carry = scene(monkeypatch)
    stove = np.array([.2, .04, .88])
    near, far = pot([.08, .03]), pot([-.11, -.12])
    monkeypatch.setattr(compound, "_parts", lambda *_: [far, near])
    monkeypatch.setattr(bowls, "locate", lambda frame: {"stove": [stove]})
    text = "put both moka pots on the stove"
    prefix = skills.propose(obs, text)
    overhead.assert_not_called()
    assert skills.Compound.handle(obs, servo, text)
    first, second = carry.call_args_list
    check_first(prefix, first)
    for move, part in [(first, near), (second, far)]:
        np.testing.assert_allclose(move.args[1], part.xy)
        assert obs.table_z+part.h-.01 < move.args[2] < obs.table_z+part.h
    np.testing.assert_allclose((first.args[4]+second.args[4])/2, stove[:2])


def test_power_must_precede_grasp(monkeypatch):
    obs, servo, _, carry = scene(monkeypatch)
    monkeypatch.setattr(compound, "_parts", lambda *_: [pot([.04, .08])])
    monkeypatch.setattr(bowls, "locate", lambda _: {"stove": [np.array([.11, .1, .93])]})
    switch = Mock(return_value=False)
    monkeypatch.setattr(fixtures, "switch", switch)
    original = Mock(return_value=object())
    monkeypatch.setattr(source, "propose", original)
    text = "turn on the stove and put the moka pot on it"
    assert skills.propose(obs, text) is original.return_value
    assert not skills.Compound.handle(obs, servo, text)
    switch.assert_called_once_with(obs, servo)
    carry.assert_not_called()


def test_ambiguous_source_and_explicit_sequence(monkeypatch):
    obs, servo, _, carry = scene(monkeypatch)
    monkeypatch.setattr(compound, "_rims", lambda _: [])
    assert skills.propose(obs, DUAL) is None
    assert not skills.Compound.handle(obs, servo, DUAL)
    carry.assert_not_called()
    original = Mock(return_value=True)
    monkeypatch.setattr(compound, "handle", original)
    text = DUAL.replace("and put", "then put")
    assert skills.Compound.handle(obs, servo, text)
    original.assert_called_once_with(obs, servo, text)


def test_hash_and_restore_all_bindings_on_exception():
    def bindings():
        return v3.episode, v3.fingerprint, v3.SKILLS["compound"], fast.propose, compound.overhead
    before = bindings()
    expected = sha256(bytes.fromhex(fast.fingerprint()) + b"scripts/long_skills.py\0"
                      + Path(skills.__file__).read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="stop"):
        with skills.long_policy():
            assert v3.fingerprint() == expected
            assert v3.SKILLS["compound"] is skills.Compound
            assert fast.propose is skills.propose
            assert compound.overhead is fast.native_eval.overhead
            raise RuntimeError("stop")
    assert bindings() == before
