"""Optional horizontal-cylinder oscillation. RGB-D and aperture only."""
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from airdive.geometry import crop
import bottle540,compose559 as c,isolate
from reach620 import Target
need=c.need

def shape(obs,b):
    p,ok=crop(obs.camera,(0,0,1000,1000))
    need(np.isfinite(p[ok]).all() and np.count_nonzero(b.observed)>120,'invalid cloud')
    need(np.all(ok[b.observed]),'body exceeds observed depth')
    # Cover boundary pixels only when consistent with both the measured hull and
    # the original depth component. No dilation of an unobserved region.
    d=p[:,:,:2]-b.xy
    u=d@b.axis
    side=d@np.array([-b.axis[1],b.axis[0]])
    z=p[:,:,2]-obs.table_z
    outside=ok&~b.observed&(z>.006)
    fringe=outside&(np.abs(u)<=.50*b.length)&(np.hypot(side,z-b.half_width)<=b.half_width)
    if fringe.any():
        near=cKDTree(p[b.observed]).query(p[fringe])[0]<.010
        outside[fringe]=~near
    need(not (outside&(np.abs(u)<.040)&(np.abs(side)<.080)).any(),'obstructed fingers')
    need(not (outside&(np.abs(u)<.5*b.length+.006)&(np.abs(side)<b.half_width+.006)).any(),'obstructed lift')
    return p[outside]

def verify(obs,b,recipe,geom):
    need(.0<b.width<.079 and b.length>2*b.width,'invalid grip width')
    grip=np.r_[b.xy,obs.table_z+b.half_width]
    hand=c.bind_arm(obs,grip,recipe.arms[0]if recipe.arms else None)
    need(.95<=obs.arms[hand].opening<=1.,'active fingers not open')
    high=np.r_[b.xy,obs.table_z+max(.104,b.width+.048)]
    pose=(hand,high,b.yaw,b.half_width)
    wp=c.oscillation(obs,pose,NS(xy=b.xy,size=[b.width,b.length]),recipe.target)
    blockers=shape(obs,b)
    side=np.array([-b.axis[1],b.axis[0]])
    for a,e in zip(wp,wp[1:]):
        for j in range(11):
            v=blockers-(a+(e-a)*j/10.)
            hazard=(np.abs(v[:,:2]@b.axis)<.5*b.length+.008)&(np.abs(v[:,:2]@side)<b.half_width+.012)&(v[:,2]>-b.half_width-.014)
            need(not hazard.any(),'bottle intersects visible obstacle')
    check=geom.verify_line(hand,[Target(np.array(p),b.yaw)for p in [high,grip,*wp]])
    need(check['pass_end'] and check['angle']==0.,'no common upright approach')
    return hand,high,grip,wp,float(check['minimum'])

def confirm(obs,lifted,hand,b,point,detail):
    need(lifted.instruction==obs.instruction and abs(lifted.table_z-obs.table_z)<.002,'camera registration changed')
    need(np.allclose(obs.camera.K,lifted.camera.K)and np.allclose(obs.camera.T,lifted.camera.T),'lost camera registration')
    need(not np.array_equal(obs.camera.depth,lifted.camera.depth),'stale depth')
    need(np.linalg.norm(lifted.arms[hand].xyz-point)<.005,'new image posture disagreement')
    xyz,ok=crop(lifted.camera,(0,0,1000,1000))
    d=xyz[:,:,:2]-b.xy
    u=d@b.axis;v=d@np.array([-b.axis[1],b.axis[0]])
    h=xyz[:,:,2]-lifted.table_z
    inside=(abs(u)<.43*b.length)&(abs(v)<.37*b.width)&ok
    remains=int((inside&(h>.006)&(h<b.width+.008)).sum())
    floor=int((inside&(abs(h)<.004)).sum())
    ends=bottle540.held(lifted,b,point)
    detail.update(ends=ends,remaining=remains,floor=floor)
    need(floor>=12 and remains<12 and min(ends)>=12,'insufficient separation at lift')

def candidate(geom,obs,servo,b,recipe,detail):
    hand,high,grip,wp,margin=verify(obs,b,recipe,geom)
    other='right'if hand=='left'else'left'
    need(servo.env.max_steps-servo.env.steps>=7*(3+len(wp)),'insufficient ticks')
    need(np.linalg.norm(servo.env.proprio()[hand].xyz-obs.arms[hand].xyz)<.003,'first pose stale')
    info=dict(arm=hand,source=b.xy.tolist(),yaw=b.yaw,margin=margin,length=b.length,width=b.width,sweep=np.asarray(wp).tolist())
    detail['horizontal']=info
    def reach(phase,p,opening,dwell=1,tol=.008):
        servo.move(hand,p,opening,b.yaw,phase,dwell=dwell,tolerance=tol)
        if servo.done:return
        state=servo.env.proprio()
        need(np.linalg.norm(state[hand].xyz-p)<=tol and servo.lean[hand][0]==0.,'changed pose')
        need(np.linalg.norm(state[other].xyz-obs.arms[other].xyz)<.005,'opposite arm moved')
        if opening:need(state[hand].opening>.94,'fingers closed during approach')
        else:need(.05<state[hand].opening<.96,'unconfirmed closure')
        return state[hand]
    for phase,point,tol in [('approach',high,.008),('lower',grip,.004)]:
        reach(phase,point,1.,tol=tol)
        if servo.done:return info
    closed=reach('grasp',grip,0.,dwell=3)
    if servo.done:return info
    raised=reach('lift',wp[0],0.)
    if servo.done:return info
    need(abs(raised.opening-closed.opening)<.09,'slip at lift')
    confirm(obs,servo.env.observe(),hand,b,raised.xyz,info)
    for point in wp[1:]:
        now=reach('oscillate',point,0.)
        if servo.done:break
        need(abs(now.opening-raised.opening)<.09,'slip in motion')
    return info

def hook(geom):
    default=c.execute
    def execute(obs,servo,recipe,detail,index,visual,previous):
        if recipe.op=='oscillate'and recipe.items==('bottle',) and index==0 and previous is None:
            found=isolate.bodies(obs,visual.source)
            detail['horizontal_count']=len(found)
            need(len(found)<=1,'ambiguous tapered bottle')
            if found:return candidate(geom,obs,servo,found[0],recipe,detail)
        return default(obs,servo,recipe,detail,index,visual,previous)
    return patch.object(c,'execute',execute)
