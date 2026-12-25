"""Experimental two-handed action adapter, never a fallback for unknown tasks."""
from dataclasses import dataclass
from unittest.mock import patch
from time import perf_counter
import numpy as np
from airdive.api import Target
from airdive.planner import PlanningError
from airdive.adapters import robotwin
from scripts import tick_twin,motion_eval,twin_eval

from paired import need

ARMS=('left','right')

@dataclass
class Synchronous:
    hands:tuple
    arm:str='left'  # Legacy end-of-command timing only. Physics samples both.

def action(command,poses,openings):
    if not isinstance(command,Synchronous):return twin_eval.action(command,poses,openings)
    need(tuple(t.arm for t in command.hands)==ARMS,'two ordered targets required')
    need(len(poses)==len(openings)==2,'two measured hands required')
    halves=[]
    for i,t in enumerate(command.hands):
        origin=robotwin._pinch(poses[t.arm])
        need(np.linalg.norm(t.xyz-origin)<=.145,'synchronized step would saturate')
        proposal=twin_eval.action(t,poses,openings).reshape(2,8)[i]
        need(np.linalg.norm(robotwin._pinch(proposal)-t.xyz)<.00001,'target changed by adapter')
        halves.append(proposal)
    need(np.linalg.norm(command.hands[0].xyz-command.hands[1].xyz)>.115,'tips too close')
    return np.concatenate(halves)

class BothTicks(tick_twin.Ticks):
    def __init__(self):
        super().__init__()
        self.each={}
        self.maxima={k:0. for k in ARMS}
    def watch(self,meter,arm,when):
        # One completed scene.step, two simultaneous sensor readings.
        ms=(when-meter.start)*1000
        self.times.append(ms)
        if len(self.each)==2:return
        task=meter.env._env
        for k in ARMS:
            if k in self.each:continue
            start=meter.origin[k]
            xyz=robotwin._pinch(task.get_arm_pose(k))
            distance=float(np.linalg.norm(xyz-start))
            if not np.isfinite(distance):raise ValueError('bad paired pinch pose')
            if distance>=.001:
                item=dict(ms=ms,arm=k,step=int(task.take_action_cnt),tick=len(self.times),
                          displacement_m=distance,prior_max_m=self.maxima[k],origin=start.tolist(),xyz=xyz.tolist())
                self.each[k]=item
                if self.motion is None:self.motion=item
            self.maxima[k]=max(distance,self.maxima[k])
    def attach(self,data):
        v=super().attach(data)
        v['both_motion']=self.each
        v['both_motion_ms']=max(x['ms']for x in self.each.values())if len(self.each)==2 else None
        v['command_boundary_reference']='left pinch only'
        return v

