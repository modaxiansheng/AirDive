from types import SimpleNamespace

import numpy as np
import pytest

from scripts import plus_ground as ground, plus_rules as base


def test_noun_phrases_preserve_references_and_direction():
    instruction = "Take the curved vessel from the cooktop to a flat serving dish."
    source, goal = ground.bowls._parse(ground.normalize(instruction))
    assert "stove" in source and goal == "plate"
    assert ground.normalize("Dark-hued dish near the upper drawer") == "black bowl near the top drawer"
    assert ground.normalize("white cup beside a right saucer") == "white mug beside a right plate"
    assert ground.normalize("round container and small glazed ceramic dish") == "bowl and ramekin"
    assert ground.normalize("close the lower storage compartment") == "close the bottom drawer"


def circle(center, radius, height):
    angle = np.linspace(-1.6, 1.6, 80)
    points = np.column_stack([np.cos(angle), np.sin(angle)])*radius + center
    cloud = np.column_stack([points, np.full(len(points), height)])
    return ground.compound.Part(points.mean(axis=0), height, np.ptp(points, axis=0),
                                0., np.zeros_like(cloud), cloud)


def test_clipped_plate_fit_requires_adequate_support_and_does_not_rewrite_observation():
    arc = circle([.06, -.15], .067, .018)
    corrected, = ground._plates([arc])
    assert np.allclose(corrected.xy, [.06, -.15])
    assert np.allclose(corrected.size, [.134, .134])
    assert arc.size[0] < .10
    assert ground._edge(arc.points[:10], arc.h, .05, .09) is None
    tall = circle([.06, -.15], .067, .11)
    assert next(ground._plates([tall])) is tall


def test_raised_bowl_requires_a_unique_visible_rim(monkeypatch):
    parts = [circle([-.04, .09], .054, .078)]
    frame = SimpleNamespace(table_z=.7)
    monkeypatch.setattr(ground.compound, "_parts", lambda *unused: iter(parts))
    assert np.allclose(ground._raised(frame, "on the stove"), [-.04, .09, .778])
    assert ground._raised(frame, "near the plate") is None
    parts.append(circle([.15, .24], .052, .079))
    assert ground._raised(frame, "on the stove") is None


def test_handle_positions_use_absolute_table_height(monkeypatch):
    frame = SimpleNamespace(table_z=.75)
    bars = [np.array([.1, -.08, z]) for z in (.05, .12, .19)]
    monkeypatch.setattr(ground.fixtures, "handles", lambda obs: [])
    monkeypatch.setattr(ground.fixtures, "_scene", lambda obs: (None, None))
    monkeypatch.setattr(ground.hardware, "_cabinet", lambda xyz: (None, None, bars))
    assert np.allclose(ground._handles(frame), np.array(bars)+[0., 0., .75])


def test_aligned_pull_bars_reject_clutter_under_tinted_lighting(monkeypatch):
    frame = SimpleNamespace(table_z=.75)
    cloud = np.zeros((75, 130, 3))
    rgb = np.full((75, 130, 3), 100.)
    for row, x, y, z in ((0, .1, -.08, .05), (20, .1, -.21, .12),
                          (40, .1, -.21, .19), (60, -.1, .12, .05)):
        i, j = np.indices((10, 35))
        patch = np.s_[row:row+10, :35]
        cloud[patch] = np.stack([x+(j-17)*.0025, y+(i-4.5)*.002, z+i*.001], -1)
        rgb[patch] = [30., 35., 31.]
    monkeypatch.setattr(ground.fixtures, "_scene", lambda obs: (cloud, rgb.transpose(2, 0, 1)))
    bars = ground._handles(frame)
    assert len(bars) == 3 and np.allclose(np.array(bars)[:, 0], .1)
    assert bars[0][1] > bars[1][1] and bars[0][2] < bars[1][2] < bars[2][2]


def test_bowl_relation_can_recover_a_missing_rim(monkeypatch):
    frame = SimpleNamespace(table_z=.8)
    scene = dict(bowl=[np.array([.2, -.2, .85])], ramekin=[])
    parts = [circle([-.12, .11], .043, .043), circle([-.12, .25], .054, .051)]
    monkeypatch.setattr(ground.compound, "_parts", lambda *unused: iter(parts))
    selected = ground._by_ramekin(frame, scene, "next to the ramekin")
    assert np.allclose(selected, [-.12, .25, .851])
    assert not scene["ramekin"] and len(scene["bowl"]) == 1


def test_cup_routing_reuses_existing_grasp_and_restores_part_detector(monkeypatch):
    arc = circle([.06, -.15], .067, .018)

    def detector(*args):
        yield arc

    def cups(obs, servo, text):
        assert "left plate" in text and "right plate" in text
        corrected, = ground.compound._parts(obs, .005, .046)
        return np.allclose(corrected.size, [.134, .134])

    monkeypatch.setattr(ground.compound, "_parts", detector)
    monkeypatch.setattr(ground.compound, "_cups", cups)
    assert ground.combined(None, None, "move cups to the right saucer and the left dish")
    assert ground.compound._parts is detector


def test_bottle_geometric_fallback_only_when_color_is_missing(monkeypatch):
    def detect(xyz, rgb):
        return None

    monkeypatch.setattr(ground.fixtures, "_bottle", detect)
    monkeypatch.setattr(ground.hardware, "_neck", lambda xyz: "neck")
    monkeypatch.setattr(ground.hardware, "handle",
                        lambda *unused: ground.fixtures._bottle(None, None) == "neck")
    assert ground.fixture(None, None, "move a bottle to a rack")
    assert ground.fixtures._bottle is detect


def test_nested_registry_and_projection_are_restored_on_error():
    old = ground.evaluate.SKILLS.copy()
    before = ground.compound.overhead
    with pytest.raises(RuntimeError, match="interrupt"):
        with ground.skills():
            assert ground.evaluate.SKILLS["bowls"].handle is ground.place_bowl
            assert ground.evaluate.SKILLS["fixtures"].handle is ground.fixture
            assert ground.evaluate.SKILLS["compound"].handle is ground.combined
            assert ground.evaluate.SKILLS["groceries"].handle is ground.visible.load_basket
            assert ground.compound.overhead is base.agentview
            raise RuntimeError("interrupt")
    assert ground.evaluate.SKILLS == old
    assert ground.compound.overhead is before
