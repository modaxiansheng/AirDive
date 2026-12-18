"""Push a flat packet along its long edge using a measured cooktop and top face."""
import numpy as np,re
from . import repair,v4
from airdive_v3 import fixtures
from airdive.planner import PlanningError

def recover(obs,servo,text,events):
    if not all(k in text for k in ('push','cream cheese','stove','front')):return False
    if re.search(r"\b(?:not|instead|or|except|never|avoid|without)\b",text):return False
    src=repair.unique(repair.planar_packet(fixtures._scene(obs)[0]))
    stove=v4.burner(obs)
    if src is None or stove is None:return False
    z=obs.table_z+.008
    dy=stove[1]-src[1]
    if not (.05<abs(dy)<.25 and .16<src[0]-stove[0]<.34):return False
    sign=np.sign(dy)
    events.append(dict(top=src.tolist(),stove=stove.tolist()))
    def move(pos,phase,dwell=0,limit=28):
        if not servo.done:
            fixtures._move(servo,pos,0.,phase,np.pi/2,pitch=-sign*.55,tolerance=.004,dwell=dwell,limit=limit)
    start=np.r_[src[0],src[1]-.038*sign,z]
    move(start+[0.,0.,.145],'stage packet')
    move(start,'seat packet')
    end=np.r_[src[0],stove[1]-.027*sign,z]
    for p in np.linspace(start,end,8)[1:]:
        move(p,'push packet',limit=7)
    move(end+[0.,0.,.133],'clear packet')
    if servo.done:return True
    visible=repair.unique(repair.planar_packet(fixtures._scene(servo.env.observe())[0]))
    if visible is None:return True
    events.append(dict(reobserved=visible.tolist()))
    if abs(visible[1]-stove[1])>.054 or abs(visible[0]-src[0])>.075:return True
    dx=visible[0]-(stove[0]+.166)
    if dx<.012 or dx>.18:return True
    from airdive_v2 import servo as module
    from .lateral import SideTilt
    from unittest.mock import patch
    edge=np.r_[visible[0]+.062,visible[1],z]
    goal=np.r_[visible[0]+.05-dx,visible[1],z]
    with patch.object(module,'Tilt',SideTilt):
        def align(pos,phase,limit=30):
            if not servo.done:fixtures._move(servo,pos,0.,phase,0.,pitch=-.54,tolerance=.004,limit=limit)
        align(edge+[0.,0.,.13],'position packet')
        align(edge,'touch packet')
        for p in np.linspace(edge,goal,7)[1:]:align(p,'align packet',limit=8)
    return True
