"""Perturbed-camera grocery tests using synthetic surfaces, with no asset dependency."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import plus_carry as carry
from scripts import plus_visible


def can_scene(colors):
    xyz = np.zeros((48, 40 * len(colors), 3))
    rgb = np.zeros_like(xyz)
    for i, color in enumerate(colors):
        rows, cols = np.indices((31, 31))
        origin = .12 * i
        x = origin + (cols-15) * .002
        y = (rows-15) * .002
        region = np.s_[:31, i*40:i*40+31]
        xyz[region] = np.stack([x, y, np.full_like(x, .08)], -1)
        rgb[region] = 100
        wall = np.s_[31:, i*40:i*40+31]
        xyz[wall] = np.stack([x[:17], .03*np.ones_like(x[:17]), .06-.002*rows[:17]], -1)
        rgb[wall] = color
    return xyz, rgb.transpose(2, 0, 1)


def test_single_can_needs_visible_label_and_no_occluder():
    xyz, rgb = can_scene([[140, 80, 30]])
    assert list(carry.cans(xyz, rgb)) == ["tomato sauce"]
    xyz[5:10, 5:10, 2] = .15
    assert carry.cans(xyz, rgb) == {}
    assert carry.cans(*can_scene([[70, 70, 70]])) == {}
    assert list(carry.cans(*can_scene([[30, 40, 58]]))) == ["alphabet soup"]


def test_relative_color_survives_swapping_and_reduced_intensity():
    pale, warm = [101, 92, 98], [106, 89, 80]
    for colors, x in (([warm, pale], 0.), ([pale, warm], .12)):
        for scale in (1., .5):
            xyz, rgb = can_scene(colors)
            det = carry.cans(xyz, rgb*scale)
            np.testing.assert_allclose(det["tomato sauce"]["xy"], [x, 0.], atol=1e-6)
            np.testing.assert_allclose(det["alphabet soup"]["xy"], [.12-x, 0.], atol=1e-6)


@pytest.mark.parametrize("color,name", [([132, 90, 40], "orange juice"), ([132, 90, 81], "milk")])
def test_carton_grasp_follows_visible_seam_instead_of_nearest_side(color, name):
    row, col = np.indices((11, 21))
    xyz = np.stack([.2+.0025*row, -.3+.0025*(col-10), .14-.0035*row], -1)
    xyz[1, :, 0] = .2
    rgb = np.broadcast_to(color, xyz.shape).transpose(2, 0, 1)
    obj = carry.tall(xyz, rgb)[name]
    np.testing.assert_allclose(obj["xy"], [.2, -.3])
    assert max(obj["size"]) < .06


def test_empty_grip_rechecks_the_current_image_before_retry(monkeypatch):
    images, attempts = iter(["after uncover", "after slip"]), []

    def detect(image):
        x = .08 if image == "after uncover" else .11
        return {"milk": {"xy": np.array([x, .1])}, "basket": {"xy": np.array([.3, .03])}}

    def execute(servo, obj, box, table, delta, attempt, neighbours):
        attempts.append((attempt, obj["xy"][0]))
        return attempt > 0

    monkeypatch.setattr(carry, "detect", detect)
    monkeypatch.setattr(carry.packages, "carry", execute)
    servo = SimpleNamespace(env=SimpleNamespace(observe=lambda: next(images)), done=False)
    assert carry.load_basket(SimpleNamespace(table_z=.8), servo, "place milk into the basket")
    assert attempts == [(0, .08), (1, .11)]


def test_combined_goal_does_not_assign_one_segment_twice(monkeypatch):
    segment = {"xy": np.array([.11, .04])}
    monkeypatch.setattr(carry, "detect", lambda image: dict(
        milk=segment, ketchup=segment, basket={"xy": np.array([-.2, .06])}))
    servo = SimpleNamespace(env=SimpleNamespace(observe=lambda: None), done=False)
    assert not carry.load_basket(None, servo, "put milk and ketchup into the basket")


def test_aliases_and_registry_are_scoped_to_this_policy():
    original = carry.packages.items
    with plus_visible.skills():
        fn = carry.evaluate.SKILLS["groceries"].handle
        with carry.skills():
            assert carry.evaluate.SKILLS["groceries"].handle is carry.load_basket
            assert carry.packages.items("move the condiment for salads into the wicker bin") == [
                "salad dressing"]
            assert carry.packages.items("move condiment for greens to the shelf") == []
            assert carry.packages.items("put both butter and milk in a basket") == ["butter", "milk"]
        assert carry.evaluate.SKILLS["groceries"].handle is fn
    assert carry.packages.items is original
