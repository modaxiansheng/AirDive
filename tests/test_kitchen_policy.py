from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

from airdive.api import Camera, Arm
from airdive.planner import PlanningError
from airdive_kitchen import policy, evaluate, sensor
from airdive_casa import evaluate as first


@pytest.mark.parametrize("text, name, query", [
    ("Close the left drawer.", "slide", "grab the open drawer front"),
    ("Close the lid blender by securely placing the lid on top.", "cover",
     "grab the loose blender lid lying on the counter"),
    ("Pick the ice cube from the counter and place it in the sink.",
     "deposit", "grab the ice cube"),
])
def test_goal_and_source_are_separate(text, name, query):
    assert policy.parse(text) == (name, query)
    with pytest.raises(PlanningError):
        policy.parse("Open the cabinet")


@pytest.mark.parametrize("side", [-1, 1])
def test_fits_front_face_in_robot_coordinates(side):
    y, z = np.meshgrid(np.linspace(.18, .70, 100)*side, np.linspace(-.23, 0, 80))
    x = np.where(z < -.02, .05, .29)
    cloud = np.stack([x, y, z], axis=-1)
    start, stop = policy.drawer(cloud, side)
    assert .18 < side*start[1] < .44 and start[0] < .05
    assert start[2] < -.08 and stop == pytest.approx(.29)
    with pytest.raises(PlanningError):
        policy.drawer(cloud, -side)


def test_single_visible_candidate_can_bypass_missing_box_but_not_an_ambiguity():
    a, b = NS(uv=np.array([250., 500.])), NS(uv=np.array([750., 500.]))
    assert policy.choose([a], None) is a
    assert policy.choose([a, b], (640, 370, 880, 660)) is b
    with pytest.raises(PlanningError):
        policy.choose([a, b], None)


def test_deposit_moves_to_observed_depression_after_grasp():
    # Synthetic top view of a cube next to a wide, deep sink.
    shape = (256, 320)
    rgb = np.zeros((*shape, 3), np.uint8)
    depth = np.ones(shape)
    depth[82:96, 122:136] = .95
    depth[120:206, 144:235] = 1.16
    rgb[82:96, 122:136] = [110, 160, 195]
    K = np.array([[250., 0., 40.], [0., 250., 130.], [0., 0., 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 1.
    moves = {}
    def move(arm, xyz, opening, yaw, phase, **_):
        moves[phase] = (xyz, opening)
    env = NS(proprio=lambda: {"right": Arm(np.zeros(3), .4)})
    servo = NS(move=move, done=False, env=env)
    f = Future()
    f.set_result(None)
    detail = {}
    policy.execute(servo, "deposit", Camera(rgb, depth, K, T), np.zeros(3), np.eye(3),
                   "put the ice cube in the sink", f, detail)
    assert moves["approach"][1] == 1 and moves["grasp"][1] == 0
    assert moves["grasp"][0][1] > 0 > moves["release"][0][1]
    assert moves["release"][1] == 1 and detail["receivers"] == 1


def test_view_is_anchored_to_arm_not_world_origin():
    base = np.array([2., 1., .8])
    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    robot = NS(composite_controller=NS(get_controller_base_pose=lambda arm: (base, rot)))
    obs = NS(instruction="Close the right drawer", table_z=.9)
    origin, _, point, direction, *_ = sensor.viewpoint(NS(robot=robot), obs)
    assert base[2] == .8 and origin[2] == .9
    assert point[0] > base[0]
    np.testing.assert_allclose(direction, [0., 1., 0.])
    assert evaluate.fingerprint() != first.fingerprint()
