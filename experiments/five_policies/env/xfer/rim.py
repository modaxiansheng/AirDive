"""Four rim grasps. Same perception, motion primitive, lifting path height and dwell times."""
import sensor,numpy as np
from airdive_v3 import bowls,evaluate
from airdive.planner import PlanningError

def orient(v):
    y=float(np.arctan2(-v[0], v[1]))
    if y>np.pi/2:return -1,y-np.pi
    if y < -np.pi/2:return -1,y+np.pi
    return 1,y

def library(o,start):
    scene=bowls.locate(o)
    text,kind=bowls._parse(o.instruction)
    assert kind=='plate'
    src=bowls._select(scene,text,o.table_z)
    dst=scene[kind][0] if scene[kind] else None
    bank=dict(source=src,destination=dst,rims=scene['bowl'],grips={})
    if src is None or dst is None:return bank
    v=start[:2]-(src[:2]+dst[:2])/2
    if np.linalg.norm(v)<1e-6:v=np.array([-1.,0.])
    side=-1 if src[1]>0 else 1
    others=[z[:2] for key in ('bowl','ramekin','cookie','stove','cabinet')for z in scene[key] if np.linalg.norm(z[:2]-src[:2])>.04]
    def criterion(d):
        c=src[:2]+.086*d
        clearance=min([np.linalg.norm(c-e) for e in others]+[.15])
        return (float(clearance),float(v@d))
    free=max([np.array([np.cos(t),np.sin(t)]) for t in np.arange(16)*np.pi/8],key=criterion)
    bank['grips']={'N':orient(v),'K':(side,0.),'R':(1,np.pi/2),'U':orient(free)}
    return bank

def execute(obs,env,arm,t0,events,eye,receipt):
    moves=[]; servo=evaluate.Continuation(env,t0,moves)
    start=obs.arms['right'].xyz
    servo.move('right',np.r_[-.315,start[1],obs.table_z+.29],1.,0.,'uncover',limit=20,tolerance=.015)
    assert not servo.done
    initial=library(obs,start)
    take=arm in 'DXYW'
    top=obs
    if take:
        top=eye.render(env,obs)
        eye.frames.append(top)
    plans=library(top,start) if take else initial
    key=dict(D='N',X='U',Y='R',W='K').get(arm,arm)
    src,dst=plans['source'],plans['destination']
    eye.log.append(dict(libraries=initial,options=plans,view=take,image=sensor.image(top),step=env.steps,selected=key))
    events.append(dict(pick=src,target=dst))
    fail=None
    if not plans['grips']:fail='missing rim or plate'
    else:
        side,yaw=plans['grips'][key]
        try:bowls.transfer(servo,src,dst,side=side,yaw=yaw)
        except PlanningError as ex:fail=str(ex)
    return dict(instruction=obs.instruction,route=['plate'],moves=moves,chosen=key,failure=fail)
