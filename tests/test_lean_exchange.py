"""Observation-only exchange tests. No simulator or task metadata."""
from types import SimpleNamespace

import numpy as np
import pytest

from airdive_lean import exchange
from airdive_lean.regions import Decline


def surface(occupied, *, button=True, offset=.0):
    y, x = np.mgrid[-.21:.21:.002, -.31:.31:.002]
    z = np.zeros_like(x)
    for k, xc in enumerate((-.12, 0., .12)):
        xc += offset
        z[(x-xc)**2+y*y <= .04**2] = .005
        if k in occupied:
            z[(abs(x-xc) < .018) & (abs(y) < .018)] = .04
    if button:
        z[(x-offset)**2+(y+.115)**2 < .027**2] = .035
    return x, y, z, z > .005, np.zeros((*z.shape, 3), np.uint8)


@pytest.mark.parametrize("positions", [(0, 1), (0, 2), (1, 2)])
def test_relative_support_assignment(monkeypatch, positions):
    cloud = surface(positions, offset=.042)
    monkeypatch.setattr(exchange, "view", lambda _: cloud)
    mats, blocks, button = exchange.inspect(SimpleNamespace(table_z=.73))
    assert len(mats) == 3 and sorted(blocks) == list(positions)
    assert np.allclose(button, [.042, -.115, .765], atol=.002)


@pytest.mark.parametrize("occupied,cap", [((0,), True), ((0, 1, 2), True), ((0, 1), False)])
def test_missing_or_ambiguous_roles(monkeypatch, occupied, cap):
    monkeypatch.setattr(exchange, "view", lambda _: surface(occupied, button=cap))
    with pytest.raises(Decline):
        exchange.inspect(SimpleNamespace(table_z=.73))


def test_no_stroke_on_unmoved_block(monkeypatch):
    monkeypatch.setattr(exchange, "press_once", lambda *a, **k: pytest.fail("unexpected press"))
    monkeypatch.setattr(exchange, "view", lambda _: surface((0, 2)))
    obs = SimpleNamespace(table_z=.73, instruction=(
        "Swap the two blocks using the empty mat, pressing the button after each move."))
    policy = exchange.ExchangePolicy(lambda: obs)
    monkeypatch.setattr(policy, "_transfer", lambda *a, **k: iter(()))
    assert policy({"last": None}) == {"op": "stop"}
    assert policy.count == 0 and policy.reason == "unexpected mat occupancy"
