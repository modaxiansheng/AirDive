from types import SimpleNamespace

import numpy as np
import pytest

from airdive.api import Camera, Observation
from airdive.geometry import crop
from airdive.planner import PlanningError
from airdive_transfer import groceries as transfer_groceries
from airdive_v3 import compound, evaluate, groceries, view
from scripts import plus_rules as plus


def observation():
    shape = (9, 9)
    depth = np.full(shape, np.nan)
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    depth[4, 4] = .93
    rgb[4, 4] = [20, 37, 84]
    f = 4.5/np.tan(np.pi/8)
    intrinsics = np.array([[f, 0., 4.], [0., f, 4.], [0., 0., 1.]])
    transform = np.eye(4)
    transform[:3, :3] = [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]
    transform[2, 3] = 1.08
    return Observation("move the box", Camera(rgb, depth, intrinsics, transform), {}, 0.)


def test_projection_preserves_measured_points_and_unobserved_areas():
    obs = observation()
    projected = plus.project(obs, width=9, rows=9)
    cloud, valid = crop(projected.camera, (0, 0, 1000, 1000))
    assert valid.sum() == 9
    assert valid[3:6, 3:6].all() and not np.isfinite(projected.camera.depth[0, 0])
    assert np.allclose(cloud[4, 4], [0., 0., .15])
    assert np.array_equal(projected.camera.rgb[4, 4], obs.camera.rgb[4, 4])
    assert np.isfinite(obs.camera.depth).sum() == 1


def test_z_buffer_and_color_use_the_same_nearest_visible_surface():
    obs = observation()
    obs.camera.depth[4, 5] = .8
    obs.camera.rgb[4, 5] = [123, 42, 13]
    frame = plus.project(obs, width=9, rows=9).camera
    assert frame.depth[4, 4] == pytest.approx(.8)
    assert np.array_equal(frame.rgb[4, 4], obs.camera.rgb[4, 5])
    assert frame.depth[4, 3] == pytest.approx(.93)
    assert np.array_equal(frame.rgb[4, 3], obs.camera.rgb[4, 4])


def test_transfer_camera_paths_read_only_the_current_wrapped_observation():
    env = SimpleNamespace(variant="plus", _wrapped_images=True, observe=observation)
    modules = (view, groceries, compound)
    original = [m.overhead for m in modules]
    registry = evaluate.SKILLS
    with plus.skills():
        assert evaluate.SKILLS["groceries"] is transfer_groceries
        for module in modules:
            assert module.overhead is plus.agentview
            frame = module.overhead(env, None, width=9, rows=9)
            assert frame.camera.depth[4, 4] == pytest.approx(.93)
        env._wrapped_images = False
        with pytest.raises(PlanningError):
            view.overhead(env, None)
    assert [m.overhead for m in modules] == original
    assert evaluate.SKILLS is registry


def test_invalid_input_cannot_trigger_a_render_fallback():
    obs = observation()
    obs.camera.depth[:] = np.nan
    with pytest.raises(PlanningError):
        plus.project(obs)
    with pytest.raises(PlanningError):
        plus.agentview(SimpleNamespace(variant="base"), None)


def test_plus_manifest_is_complete_unique_and_unpaced():
    cfg = plus.config()
    assert cfg["mesa"] and not cfg["paced"] and cfg["model"] is None
    jobs = cfg["jobs"]
    assert len({plus.digest(j) for j in jobs}) == 28
    assert all(j["variant"] == "plus" and j["seed"] == j["episode"] == 0 for j in jobs)
    for suite, indices in plus.libero_jobs.PLUS_SMOKE.items():
        assert tuple(j["task"] for j in jobs if j["suite"] == suite) == indices
        assert len(indices) == len(plus.CHANGES) == 7


