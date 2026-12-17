import threading
import time

import numpy as np
import pytest

from airdive.api import Arm, Camera, Observation
from airdive.control import rollout
from airdive.geometry import contact, crop, choose_arm
from airdive.planner import parse, PlanningError
from airdive.qwen import boxes
from airdive.run import digest


def scene():
    dep = np.ones((100, 100))
    dep[20:40, 30:60] = .94
    K = np.array([[400.,0,50],[0,400,50],[0,0,1]])
    T = np.diag([1.,-1.,-1.,1.])
    T[2,3] = 1.
    return Observation("test", Camera(np.zeros((100,100,3), dtype=np.uint8), dep, K, T),
                       {"right": Arm(np.array([0.,0.,.25]), 1.)}, 0.)


def test_rays_and_geometry():
    obs = scene()
    pts, valid = crop(obs.camera, (300,200,600,400))
    np.testing.assert_allclose(pts[10,20], [0,.047,.06])
    assert valid.all()
    point = contact(obs,(300,200,600,400))
    assert abs(point.yaw) < 1e-6
    assert 0 < point.xyz[2] < point.top
    obs.arms["left"] = Arm(np.array([-.5, .1, .2]), 1.)
    assert choose_arm(obs, np.array([-.4, .1, .2])) == "left"
    obs.camera.depth[:] = np.nan
    with pytest.raises(PlanningError):
        contact(obs, (300,200,600,400))


def test_box_validation():
    p = parse('["pick",[300,200,600,400],[600,700,800,900]]')
    assert p.action == 'pick'
    assert list(boxes('pick [30,40,60,80]', 100, 200)) == [p.source]
    for bad in ('["jump",[1,2,3,4],[3,4,5,6]]', '["pick",[1,2,3,4],[1,2,1001,4]]',
                '["press",[0,0,0,0],[1,1,3,4]]', '["lift",[1,2,3,4]'):
        with pytest.raises(PlanningError):
            parse(bad)
    assert digest(dict(config="demo_clean")) != digest(dict(config="demo_randomized"))


class Env:
    steps = 0
    max_steps = 100

    def __init__(self, obs):
        self.obs = obs
        self.called = threading.Event()
        self.targets = []

    def proprio(self):
        return self.obs.arms

    def step(self, target):
        assert threading.current_thread() is threading.main_thread()
        self.steps += 1
        self.obs.arms[target.arm] = Arm(target.xyz, target.opening)
        self.targets.append(target.opening)
        self.called.set()
        return self.steps >= self.max_steps

    def result(self):
        return {"success": False}


class Model:
    def __init__(self, env, invalid=False):
        self.env, self.invalid = env, invalid

    def predict(self, rgb, instruction, history, trace, source_ready):
        assert instruction == "test" and not history
        p = parse('["pick",[300,200,600,400],[600,700,800,900]]')
        source_ready(p.action, p.source)
        self.overlap = self.env.called.wait(.1)
        trace.total_ms = 1000 * (time.perf_counter() - trace.started)
        if self.invalid:
            raise PlanningError("missing destination")
        return p


def test_stream_overlap_and_equivalence():
    for mode in ("stream", "serial"):
        env = Env(scene())
        model = Model(env)
        out = rollout(env, env.obs, model, mode, 1)
        assert model.overlap == (mode == "stream")
        moves = [m["phase"] for m in out["moves"]]
        assert moves == ["approach","lower","grasp","lift","transport","place","release","retract"]
        assert not out["result"]["success"]


def test_truncated_stream_never_grasps():
    env = Env(scene())
    out = rollout(env, env.obs, Model(env, invalid=True), "stream", 1)
    assert env.targets == [1.]
    assert out["plans"][0]["rejected"] == "missing destination"


def test_budget():
    env = Env(scene())
    env.max_steps = 3
    assert rollout(env, env.obs, Model(env), "stream", 1)["steps"] == 3
