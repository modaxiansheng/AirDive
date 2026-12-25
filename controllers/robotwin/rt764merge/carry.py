"""Measured single-can approach and carried tilt correction. Observation only."""
from contextlib import contextmanager
from unittest.mock import patch
import re
import numpy as np
import cv2
import cylinder
from airdive.geometry import crop
from airdive.planner import Plan,PlanningError
from scripts import twin_table as table,twin_eval as twin
import twin_F as controller

def require(state,reason):
    if not state:raise PlanningError(reason)

def relevant(spec):
    return bool(spec and spec.get('side')=='near'and
        re.search(r'\bcan\b',spec['source'])and re.search(r'\b(?:kitchen)?pot\b',spec['reference']))

def broad(p,tab):
    a,b=p.size
    if not (.050<a<.082 and b<1.34*a and 1.2*b<p.height<2.05*b and .075<p.height<.152):return False
    dz=p.points[:,2]-tab
    cap=p.points[dz>=p.height-.004,:2]
    if len(cap)<80 or len(p.points)-len(cap)<50:return False
    span=np.ptp(cap,axis=0)
    if min(span)<.034 or max(span)>.086:return False
    if np.linalg.norm(p.cap-p.xy)>.014:return False
    hull=cv2.convexHull(cap.astype('f'))
    area=cv2.contourArea(hull)
    return .56<area/np.prod(span)<.92 and np.ptp(dz)>.55*p.height

def hue(obs,p,text):
    terms=re.findall(r'\b(?:red|orange|yellow|blue|purple|green|brown|maroon|black|white|gold|teal)\b',text)
    if not terms:return True
    # A general color modifier needs reliable evidence. Only the yellow label
    # is resolved here. All other modifiers stay with the original grounding.
    if terms!=['yellow']or not re.search(r'\byellow label\b',text):return False
    pts,valid=crop(obs.camera,(0,0,1000,1000))
    near=np.linalg.norm(pts[:,:,:2]-p.xy,axis=2)<.65*p.size[1]
    dz=pts[:,:,2]-obs.table_z
    use=near&valid&(dz>.012)&(dz<p.height-.005)
    if use.sum()<48:return False
    h,s,v=cv2.cvtColor(obs.camera.rgb,cv2.COLOR_RGB2HSV)[use].T
    return int(((h>=16)&(h<=38)&(s>65)&(v>60)).sum())>=max(15,.06*len(h))

def resolved(original,obs,parts,roles,plan,spec,log,initial):
    if not (initial and relevant(spec)and re.search(r'\bsauce can\b',spec['source'])
            and plan is not None and plan.action=='pick'):
        return original(obs,parts,roles,plan,spec,log,initial)
    old=None
    try:
        old=original(obs,parts,roles,plan,spec,log,initial)
        src=old[0]
        # A thin drink can, not an upright broad food tin.
        if not (src.size[1]<.050 and src.height>2.08*src.size[1]):return old
        reason='narrow high object'
    except PlanningError:
        if twin.overlap(plan.source,plan.destination)<=.35:raise
        reason='coincident boxes'
    candidates=[p for p in parts if broad(p,obs.table_z)and twin.overlap(plan.destination,p.box)<.10]
    log['guard570']=dict(reason=reason,options=len(candidates),raw_source=list(plan.source),raw_target=list(plan.destination))
    require(len(candidates)==1,'uncertain broad can')
    chosen=candidates[0]
    require(hue(obs,chosen,spec['source']),'label not visually confirmed')
    report={}
    p,q,scores=original(obs,parts,roles,Plan('pick',chosen.box,plan.destination),spec,report,True)
    require(np.linalg.norm(p.xy-chosen.xy)<.007 and min(q.size)>.092 and
            twin.overlap(q.box,plan.destination)>.35 and np.linalg.norm(p.xy-q.xy)>.15,'unverified can and pot')
    if old:require(np.linalg.norm(q.xy-old[1].xy)<.012,'support changed')
    vessel(obs,p,q,plan,log['guard570'])
    log['guard570'].update(selected=p.xy.tolist(),measured_box=list(chosen.box),recheck=report)
    return p,q,(float(twin.overlap(plan.source,p.box)),float(twin.overlap(plan.destination,q.box)))

def gap(frame,src,xyz,pinch):
    points,valid=crop(frame.camera,(0,0,1000,1000))
    cloud=points[valid]
    # Bound the swept volume with a sphere centred on the pinch. Include a
    # margin for measured contact and visible cap centre offset.
    radius=.50*max(src.size)+np.linalg.norm(src.cap-src.xy)+.004
    swept=float(np.hypot(radius,max(pinch,src.height-pinch)))
    nearby=np.linalg.norm(cloud[:,:2]-xyz[:2],axis=1)<=swept+.010
    require(nearby.sum()>=40,'unobserved sweep')
    norms=np.linalg.norm(cloud[nearby]-xyz,axis=1)
    gap=float(norms.min()-swept)
    require(gap>.008,'no measured reorientation clearance')
    return gap

def corridor(frame,src,start,end,pinch):
    points,valid=crop(frame.camera,(0,0,1000,1000))
    cloud=points[valid]
    radius=.50*max(src.size)+np.linalg.norm(src.cap-src.xy)+.004
    swept=float(np.hypot(radius,max(pinch,src.height-pinch)))
    v=end-start
    vv=float(v@v)
    require(np.isfinite(vv)and vv>0 and vv<=.06001**2,'bad correction span')
    # A continuous collision bound for the whole segment, and support
    # evidence at both ends and mid-span. The original can remains included.
    for loc in [start,(start+end)/2.,end]:gap(frame,src,loc,pinch)
    rel=cloud-start
    projection=np.clip((rel@v)/vv,0.,1.)
    d=np.linalg.norm(rel-projection[:,None]*v,axis=1)
    witness=float(np.min(d)-swept)
    require(witness>.008,'partial transfer sweep blocked')
    return witness

def tracked_transfer(original,obs,servo,src,pose,goal,height,audit,**kwargs):
    arm,high,yaw,pinch=pose
    move=servo.move
    detail=dict(type='carry_guard',source=src.xy.tolist(),arm=arm)
    audit.append(detail)
    def close_pose():
        state=servo.env.proprio()[arm]
        require(np.isfinite(np.r_[state.xyz,state.opening]).all(),'unreadable arm state')
        return state
    def grip():
        state=close_pose()
        require(.05<state.opening<.95 and abs(state.opening-detail['closed'])<.06,'inconsistent grip')
        return state
    def guarded(a,xyz,opening,y,phase,**kw):
        if servo.done:return
        require(a==arm,'unexpected hand')
        xyz=np.asarray(xyz,float)
        lean=servo.lean.get(a,(0.,0.))
        if phase=='lower'and lean[0]>=.52:
            # Do not repeat a steep wrist path into the lid. Re-aim above it.
            now=close_pose()
            pre=high.copy()
            pre[2]=obs.table_z+src.height+.032
            require(now.opening>.95 and now.xyz[2]>=pre[2] and
                    np.linalg.norm(now.xyz[:2]-pre[:2])<.010,'unverified hover')
            require(servo.env.max_steps-servo.env.steps>=18,'no room for open staging')
            detail['before_lower']=[float(lean[0]),float(lean[1])]
            servo.lean[a]=(max(0.,lean[0]-.27),lean[1])
            move(a,pre,1.,y,'level_open',tolerance=.004)
            if servo.done:return
            now=close_pose()
            require(np.linalg.norm(now.xyz-pre)<.008 and now.opening>.95 and servo.lean[a][0]<.52,
                    'unable to reorient above can')
        if phase=='grasp':
            now=close_pose()
            require(now.opening>.95 and np.linalg.norm(now.xyz-xyz)<.008,'lower not verified')
        if phase=='transport':
            now=grip()
            hold=detail['hold']
            reach=float(np.linalg.norm(xyz-now.xyz))
            detail.update(before_carry=list(map(float,lean)),reach_m=reach)
            if lean[0]>=.52 and lean[0]>hold[0]+.12 and reach>.15:
                require(abs(lean[1]-hold[1])<.02 and abs(lean[0]-hold[0])<=.28,
                        'unverified pre-carry rotation')
                require(servo.log and servo.log[-1]['phase']=='lift' and
                        np.linalg.norm(now.xyz-np.array(servo.log[-1]['xyz']))<.008,'lift incomplete')
                require(servo.env.max_steps-servo.env.steps>=21,'insufficient carry reserve')
                step=xyz-now.xyz
                step[2]=0.
                length=float(np.linalg.norm(step))
                require(length>.14,'non-horizontal carry')
                via=now.xyz+step*(.06/length)
                detail['via_gap']=corridor(obs,src,now.xyz,via,pinch)
                detail['partial']=via.tolist()
                servo.lean[a]=tuple(hold)
                move(a,via,0.,y,'settle_carry',tolerance=.004,dwell=2)
                if servo.done:return
                after=grip()
                require(np.linalg.norm(after.xyz-via)<.008 and servo.lean[a]==tuple(hold),
                        'short carry could not settle')
        if phase=='place':
            now=grip()
            hold=detail['hold']
            slope=float(abs(lean[0]-hold[0]))
            detail.update(requested_tilt_change=slope, before_place=list(map(float,lean)))
            if slope>.12:
                dest=np.array(servo.log[-1]['xyz'])
                require(servo.log[-1]['phase']=='transport'and np.linalg.norm(now.xyz-dest)<.008,'transport incomplete')
                require(servo.env.max_steps-servo.env.steps>=14,'no room for recovery')
                detail['gap_m']=gap(obs,src,now.xyz,pinch)
                require('partial'not in detail,'second correction blocked')
                if hold[0]==0. and abs(lean[0]-.27)<1e-6:
                    # A vertical arm has no tilt azimuth. The settled mild
                    # pitch may be retained only through a stable descent.
                    require(np.isfinite(lean).all(),'invalid axis')
                    detail['settled_tilt']=list(map(float,lean))
                else:
                    require(abs(lean[1]-hold[1])<.02 and slope<=.28,'unverified yaw or sweep')
                    servo.lean[a]=tuple(hold)
                    move(a,dest,0.,y,'restore_closed',tolerance=.004,dwell=2)
                    if servo.done:return
                    after=grip()
                    require(np.linalg.norm(after.xyz-dest)<.008 and servo.lean[a]==tuple(hold),
                            'closed correction incomplete')
        if phase=='release':
            # Stop closed when placement control silently accepts a drift
            # between 5 and 24 mm or changes tilt during final descent.
            now=grip()
            require(np.linalg.norm(now.xyz-xyz)<.008,'place not verified')
            require(np.max(abs(np.array(lean)-detail.get('settled_tilt',detail['hold'])))<.02,'place tilt mismatch')
            detail['release_check']={'opening':float(now.opening),
                'position_error_m':float(np.linalg.norm(now.xyz-xyz)),'lean':list(map(float,lean))}
        move(a,xyz,opening,y,phase,**kw)
        if servo.done:return
        if phase=='grasp':
            state=close_pose()
            detail.update(hold=list(map(float,servo.lean[a])),closed=float(state.opening))
            grip()
    with patch.object(servo,'move',guarded):return original(obs,servo,src,pose,goal,height,**kwargs)

@contextmanager
def activate(text,audit):
    spec=controller.parse472(text)
    if not relevant(spec):
        yield
        return
    resolve=controller._resolve509
    transfer=table.transfer
    def wrap(*args):return resolved(resolve,*args)
    def carry(o,s,p,pose,goal,height,**kw):return tracked_transfer(transfer,o,s,p,pose,goal,height,audit,**kw)
    with patch.object(controller,'_resolve509',wrap),patch.object(table,'transfer',carry):
        yield

def vessel(obs,source,target,plan,log):
    """Additional identity confirmation only for a proposed *replacement*."""
    evidence=log['vessel574']={}
    fit=evidence['source_wall']=cylinder.audit(source,obs.table_z)
    require(not fit['rejected'],'no independent round wall')
    points,ok=crop(obs.camera,(0,0,1000,1000))
    z=points[:,:,2]-obs.table_z
    face=evidence['round_face']=dict(surfaces=[])
    body=controller._surfaces509(obs,points,ok,z,plan.destination,face)
    disk,=face['surfaces']
    r=disk['radius']
    delta=float(np.linalg.norm(body.xy-target.xy))
    low=min(target.height,body.height)
    evidence.update(center_difference_m=delta,smaller_height_m=float(low))
    require(delta<=min(.020,.2*r),'inconsistent vessel center')
    require(low>=max(.060,.50*r),'flat disk lacks a deep vessel')
    rel=points[...,:2]-body.xy
    radii=np.linalg.norm(rel,axis=2)
    wall=ok&(z>.008)&(z<low-.010)&(radii>.70*r)&(radii<1.30*r)
    heights=z[wall]
    evidence['wall_count']=len(heights)
    require(len(heights)>=60,'unmeasured vertical extent')
    azimuth=np.arctan2(rel[wall,1],rel[wall,0])
    sectors=(np.floor((azimuth+np.pi)*12/np.pi).astype(int))%24
    support=[]
    for i in range(24):
        sample=heights[sectors==i]
        if len(sample)<8:continue
        span=float(np.ptp(np.quantile(sample,[.1,.9])))
        if span>=.03:support.append([i,span])
    evidence['vertical_support']=support
    require(len(support)>=4,'wall coverage insufficient')
