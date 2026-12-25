"""Track the plate rim in perturbed or ordinary agent RGB-D. No state lookup."""
import numpy as np,re,time
from airdive_v3 import fixtures
from airdive_v3.bowls import _circle
from airdive.planner import PlanningError

def ring(obs,reference=None):
    xyz,(r,g,b)=fixtures._scene(obs);z=xyz[...,2]
    pts=xyz[(r-g>20)&(r>100)&(z>.008)&(z<.025),:2]
    if reference is not None:
        pts=pts[np.linalg.norm(pts-reference,axis=1)<.14]
    if len(pts)<45:return
    center,radius=_circle(pts)
    for i in range(2):
        residual=abs(np.linalg.norm(pts-center,axis=1)-radius)
        use=residual<.010
        if use.sum()<45:return
        center,radius=_circle(pts[use])
    delta=pts[use]-center
    if not .049<radius<.074 or np.linalg.eigvalsh(delta.T@delta/len(delta))[0]<.00044:return
    return center,radius
def burner(obs):
    xyz,(r,g,b)=fixtures._scene(obs);z=xyz[...,2]
    enamel=(r>170)&(g>170)&(b>170)&(z>.02)&(z<.05)
    matches=[mid for _,mid,(dx,dy,_) in fixtures._parts(xyz,enamel) if .12<dx<.24 and .12<dy<.24]
    if len(matches)==1:return matches[0][:2]
def push(obs,servo,events,feedback=True):
    def measure(view,expected=None):
        start=time.perf_counter()
        cur=ring(view,expected)
        events.append({'step':servo.env.steps,'observed':None if cur is None else [*cur[0],cur[1]],'fit_ms':(time.perf_counter()-start)*1000})
        return cur
    cur=measure(obs)
    stove=burner(obs)
    if cur is None or stove is None:return False
    src,radius=cur
    events.append(dict(stove=list(stove)))
    v=np.sign(stove[1]-src[1])
    if abs(stove[1]-src[1])<.08 or not .19<src[0]-stove[0]<.39:return False
    z=obs.table_z+.012
    offset=radius+.013
    start=np.r_[src[0],src[1]-offset*v,z]
    end=start.copy();end[1]=stove[1]-.062*v
    slope=.66
    def move(p,phase,tilt=False,**kw):
        if servo.done:return
        if tilt:
            fixtures._move(servo,p,0,phase,np.pi/2,pitch=-slope*v,**kw)
        else:
            from airdive_v2 import servo as module
            from lateral import SideTilt
            from unittest.mock import patch
            with patch.object(module,'Tilt',SideTilt):
                fixtures._move(servo,p,0,phase,0.,pitch=-.54,**kw)
    move(start+[0,0,.16],'flank plate',True)
    try:move(start,'touch table',True,tolerance=.004,limit=23)
    except PlanningError as e:
        if 'touch table stalled' not in str(e):raise
    hand=servo.env.proprio()['right'].xyz
    if not servo.done and hand[2]-z>.009:
        slope=0.43
        move(start,'reseat',True,tolerance=.004,limit=19)
    for p in np.linspace(start,end,9)[1:]:
        move(p,'slide plate',True,tolerance=.005,limit=7)
    if servo.done:return True
    move(end+[0,0,.145],'clear plate',True)
    expected=np.r_[src[0],stove[1]]
    if feedback and not servo.done:
        m=measure(servo.env.observe(),expected)
        if m is not None:
            if np.linalg.norm(m[0]-expected)>.069:raise PlanningError('rim outside correction window')
            expected=m[0]
    desired=np.r_[stove[0]+.17,stove[1]]
    vec=desired-expected
    if vec[0]>=-.018:return True
    direction=vec/np.linalg.norm(vec)
    edge=np.r_[expected-direction*(radius+.038),z]
    goal=np.r_[desired-direction*(radius+.009),z]
    move(edge+[0,0,.125],'circle plate',dwell=22)
    move(edge,'lower behind plate',limit=28)
    for p in np.linspace(edge,goal,10)[1:]:
        move(p,'align plate',limit=9,tolerance=.005)
    return True

