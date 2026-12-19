"""Offline unit tests. Fake X5 joint feedback, never a simulator result."""
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip("pyrualean")

from airdive_lean.session import start_rgbd
from pyrualean import EpisodeFinished
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.robodojo_xpl import RobodojoOfficialRobot


class JointFeedback:
    def __init__(self):
        self.frames = 0
        self.q = {arm + "_arm_joint_state":[0.]*6 for arm in kin.ARMS}
        self.q.update({arm + "_ee_joint_state":[1.] for arm in kin.ARMS})

    def obs(self):
        state = self.q.copy()
        for arm in kin.ARMS:
            pose = kin.fk(arm,state[arm+"_arm_joint_state"])
            state[arm+"_ee_pose"] = [*pose[:3,3],*kin.quat_wxyz(pose[:3,:3])]
        head = dict(color=np.full((48,64,3),self.frames,dtype=np.uint8),
                    depth=np.ones((48,64)),intrinsic_matrix=[[50,0,32],[0,50,24],[0,0,1]],
                    extrinsic_matrix=np.eye(4))
        return dict(state=state, instruction="move", vision=dict(cam_head=head),
                    layout=999, success=True)

    def step(self, action):
        self.q = action
        self.frames += 1
        return self.obs()


def test_exercise_upstream_closed_loop(tmp_path):
    env = JointFeedback()
    final = []
    def grade():
        final.append(env.frames)
        return False
    s = start_rgbd(env.obs(),env.step,grade,tmp_path,max_steps=100)
    assert type(s.robot) is RobodojoOfficialRobot and s.robot.NAME=="robodojo_xpl"
    assert s.call({"op":"back_project","row":24,"col":32})["xyz"] == (0.,0.,-1.)
    assert s.call({"op":"image"}).shape == (48,64,3)
    requests = iter([dict(op="move_pose",xyz=[.25,-.17,.975],arm="right"),
                     dict(op="grip",arm="right",gripper=1),
                     dict(op="home"), dict(op="stop")])
    views = []
    def decide(v):
        assert int(v["image"][0,0,0])==env.frames
        assert not {"success","layout","reward"} & v["state"].keys()
        assert final==[]
        views.append(v)
        return next(requests)
    result = s.run(decide)
    assert final==[env.frames] and not result["success"]
    assert result["steps"]==env.frames>0 and result["first_joint_dispatch_ms"] is not None
    assert views[1]["last"]["reached"]
    assert views[2]["state"]["right"]["gripper"]==0.
    assert views[3]["state"]["right"]["gripper"]==0.  # upstream home preserves opening
    assert views[3]["last"]["reached"]
    assert [r["tool"] for r in result["ledger"] if r["stateful"]]==["move_pose","grip","home"]
    with pytest.raises(EpisodeFinished):
        s.call({"op":"home"})


def test_stop_on_end_or_budget(tmp_path):
    for limit in (1, 30):
        env = JointFeedback()
        s = start_rgbd(env.obs(),env.step,None,tmp_path/str(limit),max_steps=limit,
                       ended=lambda:env.frames>=2)
        result = s.run(lambda _:dict(op="move_pose",xyz=[.25,-.17,.975]))
        assert result["steps"] == env.frames == min(limit,2)
        assert "success" not in result


def test_no_rgb_fallback(tmp_path):
    env = JointFeedback()
    obs = env.obs()
    obs["vision"]["cam_head"].pop("depth")
    with pytest.raises(ValueError, match="Missing RoboDojo"):
        start_rgbd(obs,env.step,None,tmp_path,max_steps=100)


def test_data_only_no_arbitrary_tool_or_paths(tmp_path):
    env = JointFeedback()
    s = start_rgbd(env.obs(),env.step,None,tmp_path,max_steps=100)
    for bad in ("import os", {"op":"exec"}, {"op":"home","payload":"code"},
                {"op":"image","camera":"../../to"}, {"op":"move_pose","xyz":[1,2,float("nan")]},
                {"op":"grip","arm":"left","gripper":True},
                {"op":"locate","text_prompt":"cube"}):
        with pytest.raises(ValueError):
            s.call(bad)
    result = s.run(lambda _:dict(op="stop"))
    assert result["steps"]==env.frames==0 and result["first_joint_dispatch_ms"] is None


def test_bad_observation_after_action_aborts_without_retry(tmp_path):
    env = JointFeedback()
    def bad_step(act):
        obs = env.step(act)
        obs["vision"]["cam_head"]["depth"][:] = np.nan
        return obs
    s = start_rgbd(env.obs(),bad_step,None,tmp_path,max_steps=10)
    with pytest.raises(ValueError,match="RGB-D"):
        s.run(lambda _:dict(op="grip",arm="left",gripper=1))
    assert env.frames == 1
    with pytest.raises(EpisodeFinished):
        s.call(dict(op="home"))
