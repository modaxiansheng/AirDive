import prepare
"""Shared upright bimanual lift. No simulator state or object identity beyond language, sensors and robot kinematics."""
from dataclasses import dataclass
import re
import os
from time import perf_counter
from unittest.mock import patch
import cv2
import numpy as np
from airdive.api import Target
from airdive.geometry import crop
from airdive.planner import PlanningError
from scripts import twin_eval as twin

import self_view
from hashlib import sha256
from pathlib import Path
import json
BASE=Path(__file__).resolve().parent
HOME_DIGEST='588565c98789ba60d8e7d23d0a8a0f7f971b0b9fb6d70af48ab7bccc51310264'
def calibration():
    data=(BASE/'open_home.json').read_bytes()
    if sha256(data).hexdigest()!=HOME_DIGEST:raise RuntimeError('wrong static-hand calibration')
    d=json.loads(data)
    d['shape']=tuple(d['shape'])
    for name in ('K','T'):d[name]=np.asarray(d[name])
    for name in ('origins','surface'):
        d[name]={k:np.array(v).reshape(-1,3) if name=='surface' else np.array(v)for k,v in d[name].items()}
    return d

HANDS=('left','right')
def need(flag,reason):
    if not flag:raise PlanningError(reason)
def request(text):
    s=' '.join(re.findall(r'[a-z]+',text.lower()))
    if re.search(r'\b(not|never|without|only|or|left|right|single|one|turn|rotate|put|place|drop|inside|into|another|other|pour)\b',s):return None
    if not re.search(r'\b(raise|lift|grip|hold|pick|grab)\b',s):return None
    roll=bool(re.search(r'\b(roller|rolling tool)\b',s))
    pot=bool(re.search(r'\b(kitchenpot|kitchen pot|cooking pot)\b',s))
    if pot==roll:return None
    if pot:
        # The pot may be the destination of a unilateral transfer.
        from scripts.twin_table import intent
        role=intent(text)
        if role and role.receiver=='pot' and role.source!='pot':return None
    if pot and not re.search(r'\b(raise|lift|upward|up|hold)\b',s):return None
    return ('shaft','grab the roller')if roll else('handles','grab the kitchenpot')

@dataclass
class Grips:
    left:np.ndarray
    right:np.ndarray
    yaw:float
    width:float
    clearance:float
    lift:float
    observed:np.ndarray

def support(obs,kind,box):
    need(box is not None and len(box)==4,'missing source')
    need(obs.camera.depth is not None and obs.camera.depth.ndim==2,"missing depth")
    cloud,good=crop(obs.camera,(0,0,1000,1000))
    h,w=good.shape
    x0,y0,x1,y1=np.rint(np.asarray(box)*[w,h,w,h]/np.float64(1000)).astype(int)
    need(0<x0<x1<w-1 and 0<y0<y1<h-1,'truncated visual source')
    bw,bh=x1-x0,y1-y0
    need(28<bw<.68*w and 6<bh<.62*h,'unsupported image region')
    # Keep the image margins for verification rather than treating a proposal crop as a true edge.
    v,u=np.indices((h,w))
    roi=(u>x0-.26*bw)&(u<x1+.26*bw)&(v>y0-.40*bh)&(v<y1+.40*bh)
    z=cloud[:,:,2]-obs.table_z
    visible=roi&good&(z>.003)&(z<(.080 if kind=='shaft'else .235))
    need(visible.sum()>=80,'missing relevant depth')
    return cloud,good,visible,z,(x0,y0,x1,y1)

def candidate(obs,kind,src):
    cloud,good,visible,z,roi=support(obs,kind,src)
    height,width=visible.shape;x0,y0,x1,y1=roi
    # Close one-pixel holes in a handle; only original sensor returns enter fits.
    closed=cv2.morphologyEx(visible.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(closed,8)
    options=[]
    for k in range(1,n):
        x,y,w,h,count=map(int,stats[k])
        if count<80 or x<2 or y<2 or x+w>width-2 or y+h>height-2:continue
        overlap=max(0,min(x+w,x1)-max(x,x0))*max(0,min(y+h,y1)-max(y,y0))
        if overlap/(w*h)<.6 or overlap/((x1-x0)*(y1-y0))<.45:continue
        m=visible&(labels==k)
        pts=cloud[m]
        if len(pts)<80:continue
        center=np.mean(pts[:,:2],axis=0)
        _,vectors=np.linalg.eigh(np.cov(pts[:,:2].T))
        t=vectors[:,1]
        if t[0]<0:t=-t
        if t[0]<.53:continue
        nrm=np.array([-t[1],t[0]])
        a,b=(pts[:,:2]-center)@t,(pts[:,:2]-center)@nrm
        low,high=np.quantile(a,[.005,.995]);span=high-low
        thickness=np.ptp(np.quantile(b,[.02,.98]))
        if kind=='shaft':
            if not (.155<span<.38 and .011<thickness<.053 and span>4*thickness):continue
            bands=[abs(a-(low+f*span))<.013 for f in (.16,.84)]
            if not all(g.sum()>15 for g in bands):continue
            reach=[]
            for ii,g in enumerate(bands):
                side=pts[g]
                top=float(np.quantile(side[:,2],.94)-obs.table_z)
                if not .012<top<.065:break
                cross=np.quantile(b[g],[.035,.965])
                if not .009<np.ptp(cross)<.052:break
                point=center+t*(low+(.16,.84)[ii]*span)+nrm*np.mean(cross)
                reach.append(np.r_[point,obs.table_z+max(.0105,top*.52)])
            if len(reach)!=2:continue
            yaw=float(np.arctan2(t[1],t[0]));openness=1.
        else:
            if not .175<span<.39 or not .085<thickness<.265 or span<1.19*thickness:continue
            top=np.quantile(pts[:,2],.91)-obs.table_z
            if not .055<top<.22:continue
            bands=[(a<low+.009)&(pts[:,2]>obs.table_z+.034),
                   (a>high-.009)&(pts[:,2]>obs.table_z+.034)]
            reach=[]
            for g in bands:
                if g.sum()<8 or np.ptp(b[g])<.022 or np.ptp(pts[g,2])>.04:break
                if np.median(pts[g,2])>obs.table_z+top-.006:break
                part=pts[g]
                xy=center+t*np.median(a[g])+nrm*np.mean(np.quantile(b[g],[.04,.96]))
                reach.append(np.r_[xy,np.median(part[:,2])-.003])
            if len(reach)!=2:continue
            t=(reach[1]-reach[0])[:2];t/=np.linalg.norm(t)
            yaw=float(np.arctan2(t[1],t[0])+np.pi/2);openness=.51
        p,q=reach
        sep=np.linalg.norm(q-p)
        if p[0]+.092>q[0]or abs(p[2]-q[2])>.012 or not .118<=sep<.4:continue
        if (q-p)[:2]@(obs.arms['right'].xyz-obs.arms['left'].xyz)[:2]<0:continue
        # Require approach space for both jaws, exclude only this observed component.
        obstacles=cloud[good&~m&(z>.015)]
        if any(np.any((np.linalg.norm(obstacles[:,:2]-e[:2],axis=1)<.072)&(obstacles[:,2]>e[2]-.018))
               for e in (p,q)):continue
        cap=float(np.quantile(pts[:,2],.995))
        options.append(Grips(p,q,yaw,openness,max(max(p[2],q[2])+.07,cap+.07),.115,m.copy()))
    need(len(options)==1,'missing or ambiguous matched pair')
    return options[0]

def path(obs,fit,geom,detail):
    from reach620 import Target as Probe
    src=np.array([fit.left,fit.right])
    staging=src.copy();staging[:,2]=fit.clearance
    start=np.stack([obs.arms[h].xyz for h in HANDS])
    # Arc toward the measured wrists as their elevation increases. Keep the final
    # short approach and first clearance segment vertical for simultaneous contact.
    delta=start.mean(axis=0)-src.mean(axis=0)
    delta[2]=0.
    toward=delta/max(.12,float(np.linalg.norm(delta)))
    toward*=min(1.,np.linalg.norm(delta)/.16)
    travel=lambda h:min(.084,.96*max(0.,h-.016))*toward
    staging+=travel(min(staging[:,2]-src[:,2]))
    count=max(1,int(np.ceil(np.max(np.linalg.norm(staging-start,axis=1))/.132)))
    seq=[('approach',start+(staging-start)*j/count,fit.width)for j in range(1,count+1)]
    above=src+[0.,0.,.016]
    if np.linalg.norm(above-staging,axis=1).max()>.054:
        seq.append(('settle',.5*(staging+above),fit.width))
    seq.append(('settle',above,fit.width))
    seq.extend([('lower',src,fit.width),('grasp',src,0.)])
    for z in (.016,.042,.078,fit.lift):
        seq.append(('lift',src+np.array([0.,0.,z])+travel(z),0.))
    gaps=[]
    for phase,pair,_ in seq:
        need(pair[0,0]+.09<pair[1,0] and np.linalg.norm(pair[1]-pair[0])>.115,'hands overlap')
        for hand,point in zip(HANDS,pair):
            r=geom.verify(hand,Probe(point,fit.yaw))
            need(r and r['clear'],'unreachable '+phase+' '+hand)
            gaps.append(float(min(r['margins'])))
    # Observed-point clearance along both approach segments and the swept envelope
    # of the raised object. This does not certify an occluded volume as free.
    cloud,valid=crop(obs.camera,(0,0,1000,1000))
    other=cloud[valid & ~fit.observed & (cloud[:,:,2]>obs.table_z+.010)]
    near=any(len(self_view.near(other,a.xyz)) for a in obs.arms.values())
    detail['home']={'visible':bool(near)}
    if near:
        (_,other),regs=self_view.remove(obs,(None,other),calibration(),strict=True)
        detail['home']['match']=regs
        detail['home']['fingerprint']=HOME_DIGEST
    if len(other):
        prev=start
        axis=src[1,:2]-src[0,:2];axis/=np.linalg.norm(axis)
        local=np.column_stack((axis,[-axis[1],axis[0]]))
        original=cloud[fit.observed]
        uv=original[:,:2]@local
        for phase,pairs,_ in seq:
            for a,b in zip(prev,pairs):
                d=b[:2]-a[:2]
                f=np.clip((other[:,:2]-a[:2])@d/max(1.e-10,d@d),0.,1.)
                proj=a[None,:]+(b-a)*f[:,None]
                near=np.linalg.norm(other[:,:2]-proj[:,:2],axis=1)<.055
                need(not np.any(near & (other[:,2]>proj[:,2]-.014)),'obstructed hand path')
            if phase=='lift':
                for alpha in (0.,.5,1.):
                    offset=(prev+alpha*(pairs-prev)-src).mean(axis=0)
                    uv1=(other[:,:2]-offset[:2])@local
                    hit=((uv1>=uv.min(axis=0)-.015)&(uv1<=uv.max(axis=0)+.015)).all(axis=1)
                    need(not np.any(hit & (other[:,2]>obs.table_z+offset[2]-.012)),'obstructed lift path')
            prev=pairs
    return seq,min(gaps)

@dataclass
class Request:
    cues:tuple
    arm:str='left'

def dual_action(target,poses,openings):
    if not isinstance(target,Request):return twin.action(target,poses,openings)
    need(tuple(v.arm for v in target.cues)==HANDS,'dual arm order')
    rows=[twin.action(v,poses,openings).reshape(2,8)[i]for i,v in enumerate(target.cues)]
    return np.concatenate(rows)

def execute(frame,servo,detail,box):
    begin=perf_counter()
    q=request(frame.instruction);need(q,'unsupported instruction')
    spec=candidate(frame,q[0],box)
    if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
    import reach620
    need(servo.env.max_steps-servo.env.steps>=24,'low action budget')
    need(all(.94<=a.opening<=1. for a in frame.arms.values()),'initial hand not open')
    seq,gap=path(frame,spec,prepare.geometry(),detail)
    detail.update(kind=q[0],grips=[spec.left.tolist(),spec.right.tolist()],minimum_ik_margin=gap,
                  time_preview_ms=1000*(perf_counter()-begin),measurement_arm='left',dual=[])
    env=servo.env;closed=None
    # Existing timing and step budget stay intact. Both projected targets are issued
    # as the two halves of the public EE action, never as separate object commands.
    with patch.object(twin.robotwin,'_action',dual_action):
        for phase,positions,opening in seq:
            if servo.done:break
            entry=dict(phase=phase,arm='left',xyz=positions[0].tolist(),other_xyz=positions[1].tolist(),
                       opening=opening,yaw=spec.yaw,at_step=env.steps,start_ms=1000*(perf_counter()-env.start))
            servo.log.append(entry)
            prev=None
            for i in range(5):
                cmds=tuple(Target(h,p,opening,spec.yaw)for h,p in zip(HANDS,positions))
                need(env.steps<env.max_steps,'exhausted budget')
                servo.done=env.step(Request(cmds))
                state=env.proprio()
                actual=np.stack([state[h].xyz for h in HANDS]);ap=[float(state[h].opening) for h in HANDS]
                residual=np.linalg.norm(actual-positions,axis=1)
                sub=dict(phase=phase,step=env.steps,actual=actual.tolist(),opening=ap,error=residual.tolist())
                detail['dual'].append(sub)
                if not servo.done:
                    need(np.isfinite(actual).all() and all(0.<=x<=1. for x in ap),'non-finite wrist')
                    if opening:
                        need(max(abs(x-opening)for x in ap)<.12,'obstructed opening')
                    if phase=='lift':
                        need(closed is not None and np.max(abs(np.asarray(ap)-closed))<.060 and all(.04<x<.88 for x in ap),'loss of bilateral hold')
                if servo.done or (residual.max()<=.007 and (phase!='grasp'or i>=2)):break
                if prev is not None and prev-residual.max()<.001 and residual.max()>.007:break
                prev=residual.max()
            entry.update(actual=actual[0].tolist(),other_actual=actual[1].tolist(),steps=env.steps-entry['at_step'],
                  aperture=ap[0],other_aperture=ap[1],error_m=float(residual.max()),lean=0.,end_ms=1000*(perf_counter()-env.start))
            if servo.done:break
            need(residual.max()<=.012,'dual '+phase+' stalled')
            if phase=='grasp':
                recent=detail['dual'][-3:]
                need(len(recent)==3 and all(r['phase']=='grasp' for r in recent),'incomplete closure')
                samples=np.stack([r['opening']for r in recent])
                need(np.all((samples[-2:]>.04)&(samples[-2:]<.88))and np.max(np.abs(samples[-1]-samples[-2]))<.04,'unstable closure')
                closed=samples[-1].copy()
            if phase in ('grasp','lift'):
                need(all(.025<x<.88 for x in ap),'unverified bilateral grip')
                need(abs(float((actual[0,2]-actual[1,2])-(positions[0,2]-positions[1,2])))<.012,'uneven lift')
    return detail
