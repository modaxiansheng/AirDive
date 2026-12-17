"""Simulator-free checks for speculative motion and RGB-D skill geometry."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.planner import PlanningError
from airdive_v3 import bowls, evaluate, fixtures, groceries, view


def _hover():
    return dict(arm="right", xyz=np.array([.1, .2, 1.05]), opening=1., yaw=0.,
                phase="approach", pitch=.1, tolerance=.005)


@pytest.mark.parametrize("height, opening, allowed", [
    (.125, 1., True), (.1249, 1., False), (.3, .9, False), (.3, 0., False),
    (np.nan, 1., False),
])
def test_preview_may_execute_only_one_high_open_waypoint(monkeypatch, height, opening, allowed):
    obs = SimpleNamespace(table_z=.875)
    servo = evaluate.Continuation(object(), 0., [])
    physical = Mock()
    monkeypatch.setattr(servo, "move", physical)

    def skill(obs, probe, text):
        probe.move("right", np.array([.1, .2, obs.table_z + height]), opening, 0.,
                   "approach", pitch=.1)
        pytest.fail("preview must stop before the next command")

    monkeypatch.setattr(bowls, "handle", lambda *_: False)
    monkeypatch.setattr(fixtures, "handle", skill)
    route = evaluate.preposition(obs, servo, "operate the fixture")
    if allowed:
        assert route == "fixtures"
        physical.assert_called_once()
        assert physical.call_args.args[2:] == (1., 0., "approach")
        assert physical.call_args.kwargs == {"pitch": .1}
        assert isinstance(servo.pending, evaluate.Preview)
    else:
        assert route is None and servo.pending is None
        physical.assert_not_called()


@pytest.mark.parametrize("change", [
    {}, {"arm": "left"}, {"xyz": [.1, .200001, 1.05]}, {"opening": 0.},
    {"yaw": .05}, {"phase": "lower"}, {"pitch": .2}, {"tolerance": .004},
])
def test_only_an_identical_first_command_can_be_reused_once(monkeypatch, change):
    servo = evaluate.Continuation(object(), 0., [])
    servo.pending = evaluate.Preview(servo.env)
    cmd = _hover()
    with pytest.raises(evaluate.Hover):
        servo.pending.move(**cmd)
    cmd["xyz"][:] = 0  # A skill may reuse its original waypoint buffer.
    execute = Mock()
    monkeypatch.setattr(evaluate.Servo, "move", execute)
    servo.move(**(_hover() | change))
    assert execute.call_count == int(bool(change))
    assert servo.pending is None
    servo.move(**_hover())
    assert execute.call_count == 1 + int(bool(change))


def test_route_change_invalidates_the_speculative_move(monkeypatch):
    """Even matching coordinates cannot be reused by a different skill."""
    obs = SimpleNamespace(instruction="move the dish", table_z=.8)
    native = SimpleNamespace(step=None, get_sim_state=lambda: np.zeros(1))
    env = SimpleNamespace(_env=native, steps=0, max_steps=10, reset=lambda: obs,
                          proprio=lambda: {"right": Arm(np.zeros(3), 1.)},
                          close=Mock(), result=lambda: {"success": False})
    monkeypatch.setattr(evaluate.libero, "make", lambda: env)
    execute = Mock()
    monkeypatch.setattr(evaluate.Servo, "move", execute)

    def approach(obs, servo, text):
        servo.move(**_hover())
        return True

    monkeypatch.setattr(bowls, "handle", approach)
    monkeypatch.setattr(fixtures, "handle", approach)
    planner = SimpleNamespace(predict=lambda text: {"scores": {"C": 1.}})
    record = evaluate.episode({}, planner, pace=False)
    assert (record["speculative"], record["selected"]) == ("bowls", "fixtures")
    assert execute.call_count == 2
    env.close.assert_called_once()


@pytest.mark.parametrize("axis,sign", [(0, 1), (1, -1)])
def test_box_grasp_moves_away_from_tall_neighbor_and_preserves_drop_offset(axis, sign):
    size = np.array([.04, .04])
    size[axis] = .08
    box = dict(name="butter", size=size, height=.03, xy=np.array([-.11, .07]))
    delta = np.array([.08, .08])
    delta[axis] = sign*.03
    neighbor = dict(height=.15, xy=box["xy"] + delta)
    basket = dict(height=.14, xy=np.array([.18, -.1]))
    shift = groceries.grasp_offset(box, [neighbor])
    assert shift[1-axis] == 0 and 0 < -shift[axis]*sign < size[axis]/2
    for other in [dict(neighbor, height=.04), dict(neighbor, xy=box["xy"]+.2)]:
        np.testing.assert_array_equal(groceries.grasp_offset(box, [other]), [0, 0])
    env = SimpleNamespace(proprio=lambda: {"right": SimpleNamespace(opening=.4)})
    path = {}
    servo = SimpleNamespace(env=env, done=False,
                            move=lambda *args, **kw: path.update({args[4]: args[1]}))
    slot = np.array([0., -.03])
    assert groceries.carry(servo, box, basket, .8, slot, 0, [neighbor])
    np.testing.assert_allclose(path["grasp"][:2], box["xy"] + shift)
    np.testing.assert_allclose(path["release"][:2], basket["xy"] + shift + slot)


def _table():
    depth = np.ones((200, 300))
    rgb = np.full((*depth.shape, 3), 125, np.uint8)
    K = np.array([[500., 0., 150.], [0., 500., 100.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.8
    return Observation("", Camera(rgb, depth, K, T), {}, .8)


def test_depth_separates_adjacent_vessels_with_touching_grey_interiors():
    obs = _table()
    row, col = np.indices(obs.camera.depth.shape)
    radius = np.hypot(row-100, col-125)
    # Brass trim with a small gap at the point of contact.
    edge = (abs(radius-28) <= 1) & (col < 151)
    obs.camera.depth[(radius <= 28) | (np.hypot(row-100, col-174) <= 22)] = .96
    obs.camera.depth[edge] = .95
    obs.camera.rgb[edge] = [210, 209, 165]
    scene = bowls.locate(obs)
    np.testing.assert_allclose(scene["bowl"], [[-.0475, 0, .85]], atol=.002)
    np.testing.assert_allclose(scene["ramekin"], [[.046, 0, .84]], atol=.003)


def test_untrimmed_bowl_requires_a_depression():
    obs = _table()
    row, col = np.indices(obs.camera.depth.shape)
    radius = np.hypot(row-100, col-150)
    obs.camera.depth[radius < 29] = .95
    assert not bowls.locate(obs)["bowl"]
    obs.camera.depth[radius < 26] = .986
    np.testing.assert_allclose(bowls.locate(obs)["bowl"], [[0, 0, .85]], atol=.001)


def test_long_reach_uses_the_rim_nearest_the_starting_hand(monkeypatch):
    obs = _table()
    obs.arms["right"] = Arm(np.array([-.2, 0., 1.15]), 1.)
    src = np.array([.145, -.075, .85])
    dst = np.array([.045, .20, .82])
    scene = dict(bowl=[src, np.array([-.2, -.15, .85])], plate=[dst],
                 ramekin=[], cookie=[src+[0., .1, -.03]])
    monkeypatch.setattr(bowls, "locate", lambda _: scene)
    servo = SimpleNamespace(done=False, move=Mock())
    assert bowls.handle(obs, servo, "put the bowl beside the cookie box on the plate")
    path = {c.args[4]: c.args[1] for c in servo.move.call_args_list}
    assert path["grasp"][0] < src[0]
    np.testing.assert_allclose(path["place"][:2]-path["grasp"][:2], (dst-src)[:2])


@pytest.mark.parametrize("instruction,item,target", [
    ("put a bottle on the top of the drawer", "bottle", "cabinet"),
    ("put a wine bottle in the bowl", "bottle", "bowl"),
    ("move cream cheese to the rack", "packet", "rack"),
])
def test_fixture_destinations_do_not_trigger_drawer_motion(monkeypatch, instruction, item, target):
    carry = Mock(return_value=True)
    monkeypatch.setattr(fixtures, "carry", carry)
    obs, servo = _table(), object()
    assert fixtures.handle(obs, servo, instruction)
    carry.assert_called_once_with(obs, servo, item, target)


@pytest.mark.parametrize("off", [False, True])
def test_stove_instruction_must_match_visible_dial_orientation(off):
    obs = _table()
    z = np.broadcast_to(np.linspace(.034, .058, 41), (13, 41))
    if off:
        z = z.T
    obs.camera.depth[:z.shape[0], :z.shape[1]] -= z
    obs.camera.rgb[:z.shape[0], :z.shape[1]] = 32
    servo = SimpleNamespace(done=False, move=Mock())
    on_text, off_text = "switch stove on", "turn off the stove"
    assert not fixtures.handle(obs, servo, on_text if off else off_text)
    servo.move.assert_not_called()
    assert fixtures.handle(obs, servo, off_text if off else on_text)
    yaws = [c.args[3] for c in servo.move.call_args_list if c.args[4] == "turn dial"]
    assert len(yaws) > 1 and np.all(np.diff(yaws) * (-1 if off else 1) > 0)


def test_close_drawer_edge_requires_clearance_before_grasp(monkeypatch):
    bars = [np.array([.1, y, z]) for y, z in [(-.2, .85), (-.2, .92), (-.05, 1.)]]
    monkeypatch.setattr(fixtures, "handles", lambda _: bars)
    monkeypatch.setattr(bowls, "locate", lambda _: {"bowl": [np.array([.0, -.05, .85])]})
    servo = SimpleNamespace(done=False, move=Mock())
    assert fixtures.handle(_table(), servo, "open the top drawer and put a bowl inside")
    above, edge, low, grip = [c.args for c in servo.move.call_args_list[:4]]
    assert [c[4] for c in [above, edge, low, grip]] == [
        "above bowl", "pass cabinet", "lower rim", "grasp rim"]
    assert edge[1][0] < low[1][0] and above[1][2] > edge[1][2] > low[1][2]
    assert [c[2] for c in [above, edge, low, grip]] == [1, 1, 1, 0]


def test_plus_cannot_request_a_clean_extra_view():
    with pytest.raises(PlanningError, match="Plus"):
        view.overhead(SimpleNamespace(variant="plus"), _table())
