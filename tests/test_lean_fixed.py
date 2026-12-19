"""Offline tests only. Set PYRUA_LEAN_ROOT for the optional pinned-program test."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyrualean")
from airdive_lean.fixed import _Colour, _INDEX, load_fixed, program_name, run_fixed


EQUATION = ("Complete the equation by selecting the correct missing number or operator "
            "and placing it on the pad, then reset the robot arm.")


@pytest.mark.parametrize("text, expected", [
    (EQUATION, "solve_equation"),
    ("Pick up the green bottle by 10 cm.", "general_pickup"),
    ("Sort the objects by category into the three baskets.", "classify_objects"),
    ("Put car objects into the left basket, chocolate_bar objects into the middle basket, "
     "and pepper objects into the right basket, then reset the robot arm.",
     "classify_objects_by_language"),
    ("Stack the blocks from bottom to top in the order of yellow, green, and red, "
     "then reset the robot arm.", "stack_blocks_by_language"),
])
def test_instruction(text, expected):
    assert program_name(text) == expected


def test_unknown_rejected_without_motion(tmp_path):
    with pytest.raises(ValueError, match="No approved"):
        load_fixed(tmp_path, "Never " + EQUATION)
    with pytest.raises(ValueError, match="segmentation"):
        load_fixed(tmp_path, "Stack the three bowls together.")


def test_no_unpinned_source(tmp_path):
    (tmp_path / "solve_equation.py").write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="Unverified"):
        load_fixed(tmp_path, EQUATION)


def test_only_rgb_public_fields():
    frame = dict(color="rgb", depth=object(), intrinsic_matrix=object(), extrinsic_matrix=object())
    env = SimpleNamespace(get_obs=lambda: dict(instruction="move", state={}, vision={"cam_head": frame},
                                               layout=33, success=True, task="hidden"))
    assert _Colour(env).get_obs() == dict(instruction="move", state={}, vision={"cam_head": {"color": "rgb"}})


def test_mask_dependencies():
    assert len(_INDEX["files"]) == 54
    assert [k for k, v in _INDEX["files"].items() if not v["needs_masks"]] == ["solve_equation"]


def test_offline_fixed_program():
    root = os.environ.get("PYRUA_LEAN_ROOT")
    if not root:
        pytest.skip("Set PYRUA_LEAN_ROOT to an existing upstream checkout")
    from test_lean_bridge import TestBridge
    programs = Path(root).resolve() / "integrations/xpolicylab/PyRUA_RSI/programs"
    fixture = TestBridge()
    fixture.setUp()
    try:
        original = fixture.sim.get_obs

        def image():
            data = original()
            data["instruction"] = EQUATION
            for camera in data["vision"].values():
                camera["color"] = np.full((480, 640, 3), 148, np.uint8)
                camera["color"][0, 0, :] = [16, 47, 158]
            data["vision"]["cam_head"]["depth"] = np.ones((480, 640), np.float32)
            return data

        fixture.sim.get_obs = image
        initial = SimpleNamespace(instruction=EQUATION, table_z=.765)
        report = run_fixed(fixture.a, initial, fixture.root / "run", programs=programs)
        assert report["steps"] == fixture.a.steps > 0
        assert fixture.sim.grade_calls == 1 and report["success"] is False
        assert report["fixed"]["primitive_calls"] > 0
        assert report["fixed"]["feedback"] == "client_ee_joint_state"
        assert not report["fixed"]["cell"].get("exception")
    finally:
        fixture.doCleanups()
