from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from airdive.api import Arm, Camera, Target
from airdive.planner import PlanningError
from airdive_casa import adapter
from airdive_kitchen import evaluate, policy
from scripts import kitchen_retry as retry


def synthetic_view():
    k = np.array([[300., 0., 20.], [0., 300., 120.], [0., 0., 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.
    return Camera(np.zeros((240, 320, 3), np.uint8), np.ones((240, 320)), k, pose)


def trial(view, text, box=None):
    moves = []
    env = NS(proprio=lambda: {"right": Arm(np.array([.24, 0., .36]), .4)},
             observe=lambda: NS(instruction=text, table_z=0.))
    def move(arm, xyz, opening, yaw, phase, **opts):
        moves.append(dict(xyz=xyz, opening=opening, phase=phase, yaw=yaw, **opts))
    servo = NS(done=False, env=env, move=move, log=moves)
    detail = {}
    retry.execute(servo, retry.parse(text)[0], view, np.zeros(3), np.eye(3), text,
                  NS(result=lambda: box), detail)
    return detail, moves


def test_cli_keeps_parent_fingerprint_and_clock(monkeypatch):
    original = evaluate.fingerprint()
    def run():
        assert evaluate.original.rollout is evaluate.rollout
        assert evaluate.original.fingerprint() == retry.fingerprint() != original
        assert policy.parse("Close the blender lid") == ("cover", "grab the loose blender lid")
        assert policy.execute is retry.execute
    monkeypatch.setattr(evaluate.original, "main", run)
    retry.main()
    assert evaluate.fingerprint() == original
    assert policy.execute is retry._execute


def test_non_citrus_deposit_is_unchanged(monkeypatch):
    route = Mock()
    monkeypatch.setattr(retry, "_execute", route)
    trial(synthetic_view(), "Pick the ice cube from the counter and place it in the sink.")
    assert route.call_count == 1


@pytest.mark.parametrize("angle", [0., 1.3, -1.5])
def test_pitch_is_forward_in_robot_frame(angle):
    basis = Rotation.from_euler("z", angle).as_matrix()
    vertical = basis @ np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    goal = Target("right", np.array([.01, 0., .02]), 0., angle)
    args = (goal, np.zeros(3), vertical, basis)
    new = retry.tilted_action(*args, axis=basis[:, 1], pitch=.35)
    np.testing.assert_allclose(new["action.end_effector_rotation"], [0., -.7, 0.], atol=1.e-8)
    for key, value in adapter.action(*args).items():
        if key != "action.end_effector_rotation":
            np.testing.assert_allclose(new[key], value)


def test_drawer_push_keeps_wrist_behind_contact(monkeypatch):
    y, z = np.meshgrid(np.linspace(-.18, -.7, 100), np.linspace(-.23, 0, 80))
    x = np.where(z < -.02, .05, .29)
    monkeypatch.setattr(retry, "scene", lambda *a: (np.stack([x, y, z], -1), z < 0))
    detail, moves = trial(synthetic_view(), "Close the right drawer")
    push = [m for m in moves if m["phase"] == "slide closed"]
    assert all(m["pitch"] > .5 and m["opening"] == 0. for m in push)
    assert push[-1]["xyz"][0] > detail["counter_edge"]
    assert adapter.action is retry._action


def test_lid_reobserves_missing_jar_before_descending(monkeypatch):
    view = synthetic_view()
    view.depth[156:196, 116:156] = .98
    view.depth[166:186, 126:146] = .96
    second = synthetic_view()
    second.depth[58:99, 144:186] = .80
    second.depth[95:110, 175:193] = .60
    render = Mock(return_value=(second, None, None))
    monkeypatch.setattr(retry.sensor, "observe", render)
    detail, moves = trial(view, "Close the blender lid")
    assert render.call_count == 1
    assert detail["reobserved"] and detail["receivers"] == 1
    assert moves[0]["phase"] == "sidestep"
    assert moves[0]["xyz"][2] > moves[1]["xyz"][2]
    assert detail["grasp"][1] < 0 < detail["target"][1]
    assert .425 < detail["release"] < .45


def test_citrus_uses_color_and_depth_over_tap():
    view = synthetic_view()
    view.depth[120:207, 140:240] = 1.15
    view.depth[62:84, 137:160] = .93
    view.rgb[62:84, 137:160] = [210, 112, 37]
    view.depth[65:83, 213:240] = .91
    detail, moves = trial(view, "Put the tangerine in the sink")
    assert .35 < detail["grasp"][0] < .45
    assert detail["grasp"][1] > 0 > detail["target"][1]
    assert [m["phase"] for m in moves].index("clear tap") < len(moves)-3
    with pytest.raises(PlanningError):
        trial(synthetic_view(), "Put the tangerine in the sink")
