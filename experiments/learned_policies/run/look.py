"""The shared overhead look for the two VLAs. Same uncover move, same overhead camera and same target choice as the
Geometry branch 'W' of camera_transfer (skill.library/rim.library, choice K), then the gripper goes to 10 cm above the target."""
import time
import numpy as np
from airdive.adapters import libero
from airdive.planner import PlanningError
from airdive_v3 import view,evaluate,groceries
import skill,rim,sensor

ABOVE=.10          # plan, section 3: about 10 cm above the target (above its highest seen surface)
TRAVEL=.29         # height over the table at which the arm crosses the scene (height of the uncover pose)

class Native:
    """The one door to the simulator: RLinf's LiberoEnv.step. Every command, look or policy, is counted here."""
    def __init__(self,renv,limit):
        self.renv=renv;self.inner=renv.env.env;self.limit=limit;self.count=0;self.success=False;self.obs=None;self.trace=[]
    def __getattr__(self,k):return getattr(self.inner,k)
    def step(self,action):
        assert not self.success and self.count<self.limit
        a=np.asarray(action);self.obs,_,term,_,_=self.renv.step(a[None]);self.count+=1
        self.success=bool(np.asarray(term).any());raw=self.renv.current_raw_obs[0]
        self.trace.append(np.r_[np.asarray(a,dtype=float),raw['robot0_eef_pos'],raw['robot0_gripper_qpos'],float(self.success)])
        return raw,0.,self.success,{}

class Bridge(libero.Libero):
    """AirDive's own adapter on top of the running RLinf environment (no reset, no second simulator)."""
    def __init__(self,native,instruction,raw,limit):
        self.variant='pro';self.resolution=384;self.max_steps=limit;self._env=native;self._instruction=instruction
        self._wrapped_images=False;self._table=None;self._success=False;self.steps=native.count;self._raw=libero._sensors(raw,False)
    def close(self):pass

def target(top,origin):
    """Target position (x, y, highest surface) by the rule of Geometry; None if the picture gives none."""
    text=' '.join(top.instruction.strip(' .').lower().split())
    if 'bowl' in text:
        bank=rim.library(top,origin);src=bank['source']
        return (None if src is None else np.array(src,dtype=float)),dict(kind='plate',rims=len(bank['rims']))
    name=groceries.items(text)[0];rec,_=skill.library(top,name,'basket',None);p=rec['plans']['K']
    d=dict(kind='basket',name=name,candidates=len(rec['bank']),assign=rec['assign_first']['K'],uncertain=p['uncertain'])
    return (None if p['pick'] is None else np.r_[p['pick'],top.table_z+p['height']]),d

def look(env,save=None):
    """uncover, one overhead picture, target, 10 cm above it. Without a target the arm returns to its start position."""
    t0=time.perf_counter();moves=[];obs=env.observe();origin=obs.arms['right'].xyz.copy();servo=evaluate.Continuation(env,t0,moves)
    rec=dict(found=False,error=None,table_z=obs.table_z,origin=origin.tolist())
    try:
        servo.move('right',np.r_[-.315,origin[1],obs.table_z+.29],1.,0.,'uncover',limit=20,tolerance=.015)
        top=view.overhead(env,obs);rec.update(shot_step=env.steps,image=sensor.image(top))
        if save:save(top)
        try:goal,info=target(top,origin);rec.update(info)
        except PlanningError:raise
        except Exception as ex:goal=None;rec['error']='localiser: '+repr(ex)[:300]
        if goal is None:
            servo.move('right',np.r_[origin[:2],max(origin[2],obs.table_z+TRAVEL)],1.,0.,'back',limit=40,tolerance=.02)
            servo.move('right',origin,1.,0.,'back to start',limit=20,tolerance=.01)
        else:
            z=goal[2]+ABOVE;rec.update(found=True,target=goal.tolist())
            servo.move('right',np.r_[goal[:2],max(z,obs.table_z+TRAVEL)],1.,0.,'over target',limit=40,tolerance=.02)
            servo.move('right',np.r_[goal[:2],z],1.,0.,'10 cm above',limit=20,tolerance=.01)
    except PlanningError as ex:rec['error']='move: '+str(ex)
    rec.update(steps=env.steps,moves=moves,seconds=time.perf_counter()-t0,end=env.proprio()['right'].xyz.tolist())
    return rec
