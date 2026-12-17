from types import SimpleNamespace

import numpy as np
import pytest

from scripts import plus_rules as base, plus_visible as visible


def can_scene(left, right):
    points = np.zeros((55, 108, 3))
    rgb = np.zeros((55, 108, 3))
    for start, x, color in ((5, -.13, left), (66, .13, right)):
        row, col = np.indices((31, 31))
        lid = np.s_[2:33, start:start+31]
        points[lid] = np.stack([x+.002*(col-15), .002*(row-15), np.full_like(row, .08, float)], -1)
        rgb[lid] = [132, 132, 132]
        wall = np.s_[33:50, start:start+31]
        row, col = np.indices((17, 31))
        points[wall] = np.stack([x+.002*(col-15), np.full_like(col, .025, float), .06-.002*row], -1)
        rgb[wall] = color
    return points, rgb.transpose(2, 0, 1)


def test_can_labels_follow_the_visible_wall_when_locations_swap(monkeypatch):
    soup, sauce = [30, 42, 67], [83, 47, 20]
    for left, right, x in [(soup, sauce, -.13), (sauce, soup, .13)]:
        scene = can_scene(left, right)
        monkeypatch.setattr(visible.fixtures, "_scene", lambda obs: scene)
        preds = visible.can_pair(None)
        assert np.allclose(preds["alphabet soup"]["xy"], [x, 0])
        assert np.allclose(preds["tomato sauce"]["xy"], [-x, 0])
    scene = can_scene(soup, soup)
    assert visible.can_pair(None) == {}


def test_container_synonyms_preserve_the_relative_instruction():
    text = "lift the curved vessel between the flat serving dish and small porcelain dish onto the plate"
    source, goal = visible.tableware._parse(visible.normalize(text))
    assert goal == "plate" and source.startswith("between the plate and ramekin")
    assert visible.normalize("close the middle drawer") == "close the middle drawer"


def test_only_close_measurements_are_averaged_after_clearing_the_view(monkeypatch):
    old, new = SimpleNamespace(table_z=.82), object()
    env = SimpleNamespace(observe=lambda: new)

    def candidates(obs):
        return {
            "alphabet soup": dict(xy=np.array([0., .005 if obs is old else .001])),
            "tomato sauce": dict(xy=np.array([.25 if obs is old else .18, .1])),
        }

    carried = []

    def carry(servo, obj, box, table, offset, attempt, neighbours):
        carried.append((obj["xy"], offset))
        return True

    monkeypatch.setattr(visible, "can_pair", candidates)
    monkeypatch.setattr(visible, "basket", lambda obs: {})
    monkeypatch.setattr(visible.packages, "carry", carry)
    text = "place the alphabet soup and the tomato sauce into the basket"
    assert visible.load_basket(old, SimpleNamespace(env=env, done=False), text)
    assert np.allclose(carried[0][0], [0., .003])
    assert np.allclose(carried[1][0], [.18, .1])
    assert np.allclose(carried[0][1], -carried[1][1])
    assert np.linalg.norm(carried[0][1] - carried[1][1]) > .063


def test_failed_motion_never_triggers_a_second_skill(monkeypatch):
    env = SimpleNamespace(steps=9)
    servo = SimpleNamespace(env=env, done=False)

    def partial(*args):
        env.steps += 1
        return False

    monkeypatch.setattr(visible.compound, "handle", partial)
    monkeypatch.setattr(visible.bowls, "handle", partial)
    assert not visible.combined(None, servo, "turn on the stove and put the moka pot on it")
    assert not visible.place_bowl(None, servo, "put the black bowl on the plate")
    assert env.steps == 11


def test_identical_inventory_and_isolated_registry():
    old, new = base.config(), visible.config()
    assert visible.OUT != base.OUT and old["code"] != new["code"]
    assert dict(old, code=new["code"]) == new
    registry, camera = visible.evaluate.SKILLS, base.view.overhead
    with pytest.raises(RuntimeError, match="stop"):
        with visible.skills():
            assert visible.evaluate.SKILLS["groceries"].handle is visible.load_basket
            assert base.view.overhead is base.agentview
            raise RuntimeError("stop")
    assert visible.evaluate.SKILLS is registry and base.view.overhead is camera


