"""Exercise the public bowl dispatch on synthetic RGB-D, without a simulator."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive_joint import libero_overlap as dispatch, libero_pose_reach as reach
from airdive_joint import libero_snapshot as snapshot
from airdive_joint.bowl_reuse import approved_bowls
from airdive_joint.runner import policy
from airdive_transfer import bowls
from airdive_v3 import evaluate


def frame(radius=None, target="plate", offset=0.):
    """A blank main view or a calibrated view of a rim and a support."""
    rows, cols = 256, 384
    y, x = np.indices((rows, cols))
    x = (x - 191.5) / 500.
    y = (127.5 - y) / 500.
    intrinsics = np.array([[500., 0., 191.5], [0., 500., 127.5], [0., 0., 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = 1.
    depth = np.ones((rows, cols))
    rgb = np.full((rows, cols, 3), 80, dtype=np.uint8)
    if radius is not None:
        if target == "plate":
            area = (x - .14)**2 + y**2 < .060**2
            rgb[area], depth[area] = [210, 150, 115], .985
        else:
            area = (abs(x - .14) < .066) & (abs(y) < .066)
            rgb[area], depth[area] = [87, 87, 87], .970
        rim = abs(np.hypot(x * .933 + .132, y * .933 - offset) - radius) < .0025
        rgb[rim], depth[rim] = [210, 209, 151], .933
    return Observation("put the bowl on the " + target,
                       Camera(rgb, depth, intrinsics, transform),
                       {"right": Arm(np.array([-.22, -.12, .30]), 1.)}, 0.)


class Waypoints:
    """Stop at the planning boundary. No motor commands or simulated feedback."""

    def __init__(self, sensor):
        self.done = False
        self.env = sensor
        self.commands = []

    def move(self, arm, xyz, opening, yaw, phase, **kwargs):
        self.commands.append((arm, xyz.dtype.str, xyz.tobytes(), opening, yaw, phase, kwargs))


@contextmanager
def scene(top, *, intercept=None, **options):
    main = frame(target=top.instruction.split()[-1])
    sensor = SimpleNamespace(steps=0, proprio=lambda: main.arms)
    state = SimpleNamespace(main=main, top=top, sensor=sensor, sink=Waypoints(sensor),
                            record=dict(events=[], checkpoint={}), renders=0, locations=0)
    original = bowls.handle
    locate = bowls.base.locate

    def render(env, obs, **kwargs):
        state.renders += 1
        return deepcopy(state.top)

    def count(image):
        state.locations += 1
        return locate(image)

    def handler(obs, servo, text):
        if isinstance(servo, evaluate.Preview):
            return original(obs, servo, text)
        return intercept(state, obs, servo, text)

    with ExitStack() as stack:
        stack.enter_context(policy("reuse-ready", state.record))
        for module in (dispatch.native_eval, dispatch.view, dispatch.groceries, dispatch.compound):
            stack.enter_context(patch.object(module, "overhead", render))
        stack.enter_context(patch.object(bowls.base, "locate", count))
        if intercept is not None:
            stack.enter_context(patch.object(bowls, "handle", handler))
        stack.enter_context(approved_bowls(state.record, **options))
        state.cache = stack.enter_context(snapshot.reuse())
        stack.enter_context(reach.stride())
        state.direct, state.evidence = dispatch.assess(main, sensor, main.instruction)
        assert state.direct == "bowls" and state.evidence["extra_view"]
        yield state


def dispatch_plan(top, **options):
    with scene(top, **options) as s:
        assert bowls.handle(s.main, s.sink, s.main.instruction)
        assert s.sink.commands[0][5] == "approach"
        assert len(s.sink.commands) >= 8
    return s


@pytest.mark.parametrize("target", ["plate", "stove"])
@pytest.mark.parametrize("offset", [-.027, .018])
@pytest.mark.parametrize("radius", [.055, .078])
def test_independent_controls_keep_route_and_every_waypoint(radius, target, offset):
    top = frame(radius, target, offset)
    baseline = dispatch_plan(top, enabled=False)
    view = dispatch_plan(top, geometry=False)
    geometry = dispatch_plan(top, second_view=False)
    both = dispatch_plan(top)
    cases = [baseline, view, geometry, both]
    for case in cases:
        assert case.direct == baseline.direct
        assert case.evidence == baseline.evidence
        assert case.sink.commands == baseline.sink.commands
    extra = int(radius > .07)
    assert [s.renders for s in cases] == [1 + extra, 1, 1 + extra, 1]
    assert [s.locations for s in cases] == [4 + 2 * extra, 4 + 2 * extra, 3 + 2 * extra, 3 + extra]
    assert [s.cache.hits for s in cases] == [1, 1 + extra, 1, 1 + extra]
    assert "bowl_cache" not in baseline.record
    assert "locate_hits" not in view.record["bowl_cache"]
    assert "additional_snapshot_hits" not in geometry.record["bowl_cache"]
    assert both.record["bowl_cache"].get("additional_snapshot_hits", 0) == extra
    assert both.record["bowl_cache"]["locate_hits"] == 1 + extra


@pytest.mark.parametrize("change", [
    "step", "new_frame", "new_sensor", "rgb", "depth", "K", "T", "table", "hand",
    "opening", "instruction", "command", "consumed", "replaced_snapshot", "mutable_alias",
])
def test_invalidate_before_the_transfer_handler(change):
    with scene(frame(.078)) as s:
        obs, sink, text = s.main, s.sink, s.main.instruction
        if change == "step":
            s.sensor.steps += 1
        elif change == "new_frame":
            obs = deepcopy(obs)
        elif change == "new_sensor":
            sink.env = SimpleNamespace(steps=0)
        elif change in ("rgb", "depth", "K", "T"):
            getattr(obs.camera, change).flat[0] += 1
        elif change == "table":
            obs.table_z += .0001
        elif change == "hand":
            obs.arms["right"].xyz[1] -= .001
        elif change == "opening":
            obs.arms["right"].opening = .9
        elif change == "instruction":
            obs.instruction += " "
        elif change == "command":
            text += " "
        elif change == "consumed":
            dispatch.view.overhead(s.sensor, obs)
        elif change == "replaced_snapshot":
            s.cache.saved = (*s.cache.saved[:-1], snapshot._snapshot(s.top))
        elif change == "mutable_alias":
            alias = s.top.camera.K.view()
            alias.flags.writeable = False
            s.cache.saved[-1].camera.K = alias
        bowls.handle(obs, sink, text)
    assert s.record["bowl_cache"] == {"approved": 1, "rejected": 1}
    assert s.cache.hits <= 1


@pytest.mark.parametrize("change", [
    "step", "main", "intrinsics", "image", "gripper", "sensor", "kwargs", "done", "other_thread",
])
def test_fresh_read_after_a_change_between_requests(change):
    def handler(s, obs, servo, text):
        read = bowls.view.overhead
        first = read(s.sensor, obs)
        assert not first.camera.depth.flags.writeable
        s.top.camera.rgb[0, 0] = [1, 2, 3]
        sensor, image, options = s.sensor, obs, {}
        if change == "step":
            sensor.steps += 1
        elif change == "main":
            obs.camera.depth[0, 0] -= .1
        elif change == "intrinsics":
            first.camera.K = first.camera.K.copy()
        elif change == "image":
            image = deepcopy(obs)
        elif change == "gripper":
            obs.arms["right"].opening = .25
        elif change == "sensor":
            sensor = SimpleNamespace(steps=0)
        elif change == "kwargs":
            options["xy"] = (0., 0.)
        elif change == "done":
            servo.done = True
        if change == "other_thread":
            with ThreadPoolExecutor(max_workers=1) as pool:
                second = pool.submit(read, sensor, image).result()
        else:
            second = read(sensor, image, **options)
        assert second.camera.rgb[0, 0].tolist() == [1, 2, 3]
        assert first.camera.rgb[0, 0].tolist() != [1, 2, 3]
        return True

    with scene(frame(.078), intercept=handler) as state:
        assert bowls.handle(state.main, state.sink, state.main.instruction)
    assert state.renders == 2 and state.cache.hits == 1
    assert "additional_snapshot_hits" not in state.record["bowl_cache"]
    assert "locate_hits" not in state.record["bowl_cache"]


def test_reuse_once_copy_geometry_and_never_cache_a_third_read():
    def handler(s, obs, servo, text):
        first = bowls.view.overhead(s.sensor, obs)
        scene1 = bowls.base.locate(first)
        scene1["plate"].clear()
        second = bowls.view.overhead(s.sensor, obs)
        assert bowls.base.locate(second)["plate"]
        assert first is not second and first.camera.depth is second.camera.depth
        with pytest.raises(ValueError):
            first.camera.depth.flags.writeable = True
        s.top = frame(.078, target="stove")
        third = bowls.view.overhead(s.sensor, obs)
        assert not bowls.base.locate(third)["plate"]
        return True

    with scene(frame(.078), intercept=handler) as s:
        assert bowls.handle(s.main, s.sink, s.main.instruction)
    assert s.renders == 2
    assert s.cache.hits == 2
    assert s.record["bowl_cache"] == {
        "approved": 1, "additional_snapshot_hits": 1, "locate_hits": 2, "fallback": 1,
    }


def test_superseding_assessment_drops_previous_geometry():
    with scene(frame(.078)) as s:
        s.top = frame(.055)
        assert dispatch.assess(s.main, s.sensor, s.main.instruction)[0] == "bowls"
        assert bowls.handle(s.main, s.sink, s.main.instruction)
    reference = dispatch_plan(frame(.055), enabled=False)
    assert s.sink.commands == reference.sink.commands
    assert s.record["bowl_cache"] == {"approved": 2, "locate_hits": 1}


def test_exception_during_a_read_restores_every_hook():
    check, handle = snapshot.VerifiedFrame.check, bowls.handle
    locate, render = bowls.base.locate, bowls.view.overhead

    def interrupted(state, obs, servo, text):
        bowls.view.overhead(state.sensor, obs)
        raise RuntimeError("interrupted transfer")

    with pytest.raises(RuntimeError, match="interrupted transfer"):
        with scene(frame(.078), intercept=interrupted) as state:
            bowls.handle(state.main, state.sink, state.main.instruction)
    assert snapshot.VerifiedFrame.check is check
    assert bowls.handle is handle and bowls.base.locate is locate
    assert bowls.view.overhead is render
    assert state.cache.saved is None
    assert state.record["bowl_cache"] == {"approved": 1}
    assert dispatch_plan(frame(.078)).record["bowl_cache"]["additional_snapshot_hits"] == 1


@pytest.mark.parametrize("opts", [{"enabled": False}, {"geometry": False, "second_view": False}])
def test_disabled_installs_no_hooks(opts):
    record = {}
    check, handle = snapshot.VerifiedFrame.check, bowls.handle
    with approved_bowls(record, **opts):
        assert snapshot.VerifiedFrame.check is check
        assert bowls.handle is handle
    assert record == {}


def test_different_immutable_image_cannot_borrow_locations():
    def handler(s, obs, servo, text):
        first = bowls.view.overhead(s.sensor, obs)
        assert bowls.base.locate(first)["plate"]
        previous = s.locations
        other = snapshot._snapshot(frame(.055, target="stove"))
        assert not bowls.base.locate(other)["plate"]
        assert s.locations == previous + 1
        return True

    with scene(frame(.078), intercept=handler) as s:
        assert bowls.handle(s.main, s.sink, s.main.instruction)
    assert s.record["bowl_cache"] == {"approved": 1, "locate_hits": 1}


@pytest.mark.parametrize("answer", ["interrupted", "compound", "no_extra_view", None])
def test_superseding_assessment_must_approve_the_same_skill(answer):
    def replace(obs, env, text):
        dispatch.native_eval.overhead(env, obs)
        if answer == "interrupted":
            raise RuntimeError("interrupted preview")
        if answer == "no_extra_view":
            return "bowls", {"extra_view": False}
        return answer, {"extra_view": True}

    with scene(frame(.078)) as s:
        if answer == "interrupted":
            with pytest.raises(RuntimeError, match="interrupted preview"):
                s.cache.check(replace, s.main, s.sensor, s.main.instruction)
        else:
            s.cache.check(replace, s.main, s.sensor, s.main.instruction)
        # Even a subsequent explicit call cannot claim the old ticket.
        assert bowls.handle(s.main, s.sink, s.main.instruction)
    assert s.record["bowl_cache"] == {"approved": 1}
    assert s.cache.hits <= 1
