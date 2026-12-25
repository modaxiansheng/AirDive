"""Bounded translations through the native mobile action, measured through the unchanged hand proprioception."""
import numpy as np,time
from unittest.mock import patch
from airdive.api import Target
from airdive_casa import adapter
from primary import need
from scripts import fixture_routes as g
def translate(servo,direction,distance,component,sign,log):
    env=servo.env
    need(.07<=distance<=.42 and component in (0,1) and abs(sign)==1,'invalid mobile geometry')
    hand=env.proprio()['right']
    need(hand.opening>.4 and hand.xyz[2]-env.table_z>.10,'insufficient height for base translation')
    initial=hand.xyz.copy()
    goal=Target('right',hand.xyz,1.)
    trace=log.setdefault('base_trace',[])
    before=env.steps
    event=dict(phase='base translation',arm='right',xyz=(hand.xyz+distance*direction).tolist(),opening=1.,yaw=0.,
               at_step=before,start_ms=(time.perf_counter()-servo.start)*1000)
    servo.log.append(event)
    stop=0;travel=0.;command=0.
    def action(*args):
        motion=np.zeros(4);motion[component]=command
        return {'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),
                'action.gripper_close':np.zeros(1),'action.base_motion':motion,'action.control_mode':np.ones(1)}
    try:
        with patch.object(adapter,'action',action):
            for k in range(66):
                remaining=distance-travel
                if remaining<.008 or stop:
                    command=0.; stop+=1
                else:command=float(sign*np.clip(remaining*10.,.48,.73))
                need(env.steps<env.max_steps,'mobile budget')
                servo.done=env.step(goal)
                if servo.done:return
                delta=env.proprio()['right'].xyz-initial
                travel=float(delta@direction)
                drift=float(np.linalg.norm(delta-direction*travel))
                trace.append([env.steps,command,travel,drift])
                need(drift<.045 and travel>-.035 and travel<distance+.055,'mobile drift')
                if travel<-.006 and k<3:sign*=-1.
                if k==10:need(travel>.005,'no base response')
                if stop>=4:break
        need(abs(travel-distance)<.035 and stop>=4,'translation unverified')
        need(env.proprio()['right'].opening>.80 and drift<.020,'arm did not track mobile movement')
    finally:
        arm=env.proprio()['right']
        event.update(steps=env.steps-before,error_m=float(np.linalg.norm(arm.xyz-hand.xyz-distance*direction)),
                     actual=arm.xyz.tolist(),aperture=float(arm.opening),end_ms=(time.perf_counter()-servo.start)*1000)
