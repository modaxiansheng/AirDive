from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from airdive.api import Target
from scripts.dojo_reach import RadialReach, radial_goals


def wrist():
    down = Rotation.from_euler('y', np.pi/2)
    return np.r_[.3, -.10, .98, down.as_quat()[[3,0,1,2]]]


def test_retract_wrist_without_moving_grasp_target():
    goal = Target('right', np.array([.3,-.10,.835]), 1., 0.)
    poses = list(radial_goals(wrist(), .145, [.3,-.45,.765], goal))
    assert len(poses) == 4
    for p in poses:
        rot = Rotation.from_quat(p[[4,5,6,3]])
        np.testing.assert_allclose(p[:3] + rot.apply([.145,0.,0.]), goal.xyz, atol=1e-8)
        assert p[1] < -.10
        assert abs(np.linalg.norm(p[3:])-1) < 1e-7
    assert not list(radial_goals(wrist(), .145, goal.xyz, goal))


def trial(outcomes):
    sim = RadialReach('robodojo','stack_blocks',0,root='.')
    sim.ik_proposals=sim.recoveries=0
    sim._grips={'right':1.}
    sim._robots={'right':SimpleNamespace(gripper_bias=.145, default_root_pos=[.3,-.45,.765])}
    api = SimpleNamespace(get_real_endpose=Mock(return_value={0:wrist()}),
                          solve_ik=Mock(side_effect=outcomes))
    sim._env = SimpleNamespace(end_flag=[False], robot_manager=api)
    sim.max_steps=20
    sim._joints=Mock(return_value={'right':np.zeros(6)})
    sim._advance=Mock(return_value=False)
    return sim


@pytest.mark.parametrize('n',[0,1,3,4,5])
def test_recovery_is_one_native_command(n):
    sim=trial([dict(status='Fail')]*n+[dict(status='Success', joint_value=np.arange(6))])
    assert not sim.step(Target('right', np.array([.3,-.05,.83]), 1., 0.))
    assert sim.ik_proposals == min(n+1,5)
    assert sim.recoveries == int(0<n<5)
    assert sim._ik_misses == int(n==5)
    sim._advance.assert_called_once()
    assert ('right' in sim._advance.call_args.args[1]) == (n<5)


def test_no_step_on_invalid_state():
    sim=trial([dict(status='Success',joint_value=[np.nan]*6)])
    with pytest.raises(ValueError):
        sim.step(Target('right', np.array([.3,-.05,.83]), 1., 0.))
    sim._advance.assert_not_called()
    sim.steps=20
    with pytest.raises(RuntimeError):
        sim.step(Target('right', np.array([.3,-.05,.83]), 1., 0.))
    sim._advance.assert_not_called()

