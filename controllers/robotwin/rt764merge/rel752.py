"""Calibrated reach and observed support for two-object spatial instructions."""
"""A pair of unambiguous physical descriptions plus a signed spatial relation."""
import re
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Relation:
    source:str
    reference:str
    side:str
    arm:Optional[str]

def parse(text,existing):
    if not isinstance(text,str):return None
    raw=" ".join(text.lower().replace("’","'").split())
    if not raw or re.search(r"\b(?:avoid|don't|neither|not|isn't|never|both|except|unless|without|instead|other arm|hands|arms|respectively|another|either|or|two|all|each|further|away|them|again|underneath|above|below|upside|backwards)\b",raw):return None
    parsed=existing(raw)
    if not parsed or parsed["side"]not in ('left','right')or parsed["arm"]not in ('left','right',None):return None
    source,reference=parsed["source"],parsed["reference"]
    def noun(s):
        if re.search(r"[!?.;,:<>/]|(?:\b(?:pick|move|put|set|place|transfer|hand|push|pull|drop|turn|bring|then|next|any|arm|you|it|this|them|that|by|either|grasp|if|on|to|into|onto)\b)(?!-sized\b)",s):return None
        if not re.fullmatch(r"[a-z0-9' -]{2,85}",s):return None
        return re.sub(r'^(?:the|a|an) ','',s)
    a,b=noun(source),noun(reference)
    if not a or not b or a==b:return None
    return Relation(source,reference,parsed['side'],parsed['arm'])


"""Separate manner of the placing motion from object and reference names."""
import re
_MODIFIER = re.compile(r"\b((?:place|put|set|position|move|transfer) (?:it|this)) (?:carefully|gently|slowly) (?=(?:to|on|at|onto|toward|towards) )")
def relation_request(text,original):
    old=original(text)
    if not isinstance(text,str)or old is not None:return old
    clean=" ".join(text.lower().replace("’","'").split())
    short,n=_MODIFIER.subn(r"\1 ",clean)
    if n!=1 or re.search(r"\b(?:unless|without|not|never|avoid|except|only|either|both|neither|other|or|if|rather|instead|don't|isn't|while|simultaneous|again|them|another|both|underneath|above|below|further|after|before|slowly|gently|carefully)\b",short):
        return
    if parse(short,original) is None:return
    return original(short)

"""A shared reachability check for relative placement. Takes only measured input."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from airdive.geometry import crop
from airdive.planner import PlanningError
from scripts import twin_table as table,twin_eval as twin
import islands

def need(c,message):
    if not c:raise PlanningError(message)

def bind_metric(frame,plan,roles,controller,log):
    """Keep a reference object separate from the far wall in image space."""
    need(plan is not None and plan.action=='pick','two visual anchors required')
    need(twin.overlap(plan.source,plan.destination)<=.12,'conflicting boxes')
    bank=[]
    for prompt in (plan.source,plan.destination):
        pieces=list(islands.components(frame,prompt))
        log.setdefault('parts',[]).append([dict(box=list(x.box),xy=x.xy.tolist(),h=float(x.height),size=x.size.tolist(),
                edge=bool(min(x.box)<1 or max(x.box)>999),n=len(x.points),iou=twin.overlap(prompt,x.box)) for x in pieces])
        for z in pieces:
            if not any(twin.overlap(z.box,r.box)>.82 and np.linalg.norm(z.xy-r.xy)<.005 for r in bank):
                bank.append(z)
    p,q,score=controller._resolve452(frame,bank,roles,plan)
    log.update(score=score,source=p.xy.tolist(),reference=q.xy.tolist())
    for u,area in [(p,plan.source),(q,plan.destination)]:
        need(twin.overlap(u.box,area)>=.35 and len(u.points)>=60,'weak object binding')
        need(min(u.box)>1 and max(u.box)<999,'region intersects border')
        need(np.ptp(u.points[:,2])>=.005,'unconfirmed body relief')
        need(np.isfinite(u.points).all(),'invalid depth')
    need(p.size[0]<.088 and p.size[1]<.185,'source too wide')
    return p,q

def supported(frame,p,q,spec,log):
    # Horizontal direction is attached to the robot, independent of image mirroring.
    axis=(frame.arms['right'].xyz-frame.arms['left'].xyz)[:2]
    span=float(np.linalg.norm(axis))
    need(span>=.20 and spec['side'] in ('right','left'),'unknown relation axis')
    axis=axis/span*(1 if spec['side']=='right' else -1)
    tangent=np.r_[-axis[1],axis[0]]
    def edge(k,d):
        return max(float(np.quantile((k.points[:,:2]-k.xy)@d,.99)),.5*k.size[0])
    margin=edge(q,axis)+edge(p,-axis)+.014
    # Keep variation transverse to the specified direction small.
    offsets=[(x,y) for x in (.11,.12,.13,.14,.15,.16,.17,.10,.095,.18)
             for y in (0.,-.012,.012,-.024,.024,-.032,.032) if x>=margin]
    log['min_separation']=float(margin)
    need(offsets,'no object-scale separation')
    offsets=np.asarray(offsets)
    points=q.xy+offsets[:,0,None]*axis+offsets[:,1,None]*tangent
    cloud,good=crop(frame.camera,(0,0,1000,1000))
    z=cloud[...,2]-frame.table_z
    floor=cloud[good&(abs(z)<.0025),:2]
    raised=cloud[good&(z>.004)]
    need(len(floor)>=100 and len(raised)>0,'missing floor or object depth')
    a,b=np.cos(p.yaw),np.sin(p.yaw)
    mesh=np.stack(np.meshgrid(np.linspace(-.49,.49,7),np.linspace(-.49,.49,7)),axis=-1).reshape(-1,2)
    footprint=np.vstack(((mesh*p.size[::-1])@np.array([[a,b],[-b,a]]),np.quantile(p.points[:,:2],np.linspace(0,1,9),axis=0)-p.xy))
    goals=points[:,None,:]+footprint
    gap=cKDTree(floor).query(goals)[0].max(1)
    collision=cKDTree(raised[:,:2]).query(goals)[0].min(1)
    choices=[]
    filtered=Counter()
    for pt,quality,free,(x,y)in zip(points,gap,collision,offsets):
        if quality>.018:filtered['support']+=1;continue
        if free<.009:filtered['obstacle']+=1;continue
        delta=pt-p.xy
        if np.linalg.norm(delta)<.028:filtered['no displacement']+=1;continue
        nearby=raised[:,:2]-p.xy
        on_path=np.linalg.norm(nearby-np.clip((nearby@delta)/(delta@delta),0,1)[:,None]*delta,axis=1)<.5*np.linalg.norm(p.size)+.014
        peak=float(np.max(raised[on_path,2]-frame.table_z,initial=0.))
        if peak>.166:filtered['path']+=1;continue
        for arm in frame.arms:
            if spec['arm'] and spec['arm']!=arm:continue
            start=frame.arms[arm].xyz[:2]
            other=frame.arms['right' if arm=='left'else'left'].xyz[:2]
            radius=max(np.linalg.norm(p.xy-start),np.linalg.norm(pt-start))
            if radius>.79*span or np.linalg.norm(pt-other)<.09:
                filtered['span']+=1;continue
            rank=abs(x-.13)+abs(y)+quality-.35*min(free,.04)+radius*.15+peak*.20
            choices.append((rank,arm,pt,peak,quality,free))
    log.update(generated=len(points),denied=dict(filtered),landings=len(choices))
    return sorted(choices,key=lambda r:(r[0],r[1]))


"""Observable bilateral clearance. All scene coordinates are public depth projections."""
import os,math,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import arm
from airdive.geometry import crop
from airdive.planner import PlanningError

def stl(data):
    n=int.from_bytes(data[80:84],'little')
    if 84+n*50!=len(data):raise PlanningError('STL size')
    d=np.dtype([('n','<3f'),('v','<9f'),('id','<u2')])
    raw=np.frombuffer(data,offset=84,count=n,dtype=d)['v']
    return raw.reshape(-1,3).astype(float)

def mesh_support():
    root=Path(os.environ['RTROOT'])/'assets/embodiments/aloha-agilex'
    arm.load_bytes(root/'config.yml',arm.CONFIG)
    robot=ET.fromstring(arm.load_bytes(root/'urdf/arx5_description_isaac.urdf',arm.URDF))
    digest=['ec3d40b39cccde0075ca3d16603f14f180fce41a46b446473d384def7a1b0be0',
            '29f7a8379cad81797e82e4ba099455cc275ac6ac5bb9e264ce46719fd7d2bb60']
    boxes=[]
    for tag in ('fl','fr'):
        sides=[]
        for i in (7,8):
            key=tag+'_joint'+str(i);joint=robot.find(f"joint[@name='{key}']")
            link=robot.find(f"link[@name='{tag}_link{i}']")
            spot=joint.find('origin')
            read=lambda e:np.fromstring(e.get('xyz'),sep=' ')
            assert joint.get('type')=='prismatic' and np.all(np.fromstring(spot.get('rpy'),sep=' ')==0)
            mo=link.find('collision/origin')
            assert np.all(read(mo)==0)and np.all(np.fromstring(mo.get('rpy'),sep=' ')==0)
            mesh=link.find('collision/geometry/mesh')
            name=mesh.get('filename');assert name.endswith(f'link{i}.STL')and not mesh.get('scale')
            vertices=stl(arm.load_bytes(root/'urdf'/name,digest[i-7]))
            points=read(spot)+vertices-[arm.PAD,0.,0.]
            from scipy.spatial import ConvexHull
            hull=points[ConvexHull(points).vertices]
            # Extreme finger separations bound the full prismatic travel.
            for opening in (0.,.045):
                sides.append(hull+opening*read(joint.find('axis')))
        boxes.append(np.vstack(sides))
    return dict(zip(('left','right'),boxes))

def floor_drop(mesh,yaw,tilt,azimuth):
    from scipy.spatial.transform import Rotation
    tip=Rotation.from_rotvec([tilt*np.sin(azimuth),-tilt*np.cos(azimuth),0.])
    az=Rotation.from_euler('ZY',[yaw,np.pi/2])
    a=(tip*az).as_matrix()[2]
    b=a*np.r_[1.,-1.,-1.]
    return -min(float(np.min(mesh@a)),float(np.min(mesh@b)))

"""A bounded lateral route before the release. No ground-truth poses."""
def calibrated_search(frame,p,q,spec,geom,log):
    import reach620
    from time import perf_counter
    tic=perf_counter()
    choices=supported(frame,p,q,spec,log)
    need(choices,'no observed release cell')
    _,high,yaw,pinch=table.grasp(frame,'stapler',p,q,0)
    xy=high[:2];z=frame.table_z
    cloud,good=crop(frame.camera,(0,0,1000,1000))
    obstacles=cloud[good&(cloud[...,2]>z+.004)]
    radius=.5*np.linalg.norm(p.size)+.014
    def obstruction(a,b):
        v=obstacles[:,:2]-a;d=b-a
        h=np.clip((v@d)/max(1.e-8,d@d),0.,1.)
        return float(np.max(obstacles[np.linalg.norm(v-h[:,None]*d,axis=1)<radius,2]-z,initial=0.))
    # All candidates keep contact origin, pinch height, and planar orientation unchanged.
    plans=[]
    for rank,arm,dst,peak,gap,free in choices:
        centre=dst+xy-p.xy
        difference=dst-p.xy
        for fraction in (None,.20,.45,.70):
            vertices=[p.xy,dst]
            top=peak
            if fraction is not None:
                middle=np.r_[dst[0],p.xy[1]+fraction*difference[1]]
                vertices.insert(1,middle)
                top=max(obstruction(a,b)for a,b in zip(vertices,vertices[1:]))
                if top>.166:continue
            height=z+max(.1,pinch+.037,pinch+top+.025)
            hover=np.r_[xy,max(high[2],height+.012-.065+.01)]
            if hover[2]>frame.arms[arm].xyz[2]:continue
            path=[hover,np.r_[xy,z+pinch]]+[np.r_[v+xy-p.xy,height]for v in vertices]
            path.extend([np.r_[centre,z+pinch+.005],np.r_[centre,height+.012]])
            score=rank-.2*peak+.30*top+(.016 if fraction is not None else 0.)
            plans.append((score,arm,dst,path,top,gap,free,fraction))
    plans.sort(key=lambda k:k[0])
    need(plans,'no free shelf')
    log['plans']=len(plans)
    mesh=mesh_support()
    original_pinch=float(pinch)
    fail=Counter()
    best={}
    for tilt in (0.,.27,.36,.42,.48,.54):
        for score,arm,dst,path,top,gap,free,fraction in plans:
            tip=geom.limits[arm].model.centre[:2]
            unit=dst-tip
            heading=float(np.arctan2(unit[1],unit[0])) if tilt else 0.
            drop=floor_drop(mesh[arm],yaw,tilt,heading)
            pinch=max(original_pinch,drop+.005)
            if pinch>min(.72*p.height,p.height-.009):
                fail['grasp exceeds observed object']+=1
                continue
            height=z+max(.1,pinch+.037,pinch+top+.025)
            path=np.array(path,copy=True)
            path[0,2]=max(high[2],height+.012-.065+.010)
            path[1,2]=z+pinch
            path[2:-2,2]=height
            path[-2,2]=z+pinch+.005
            path[-1,2]=height+.012
            if path[0,2]>frame.arms[arm].xyz[2]:continue
            targets=[reach620.Target(pt,yaw)for pt in path]
            slack=geom.limits[arm].slack(np.asarray(path),tilt)
            tag=arm+' '+str(tilt)
            if tag not in best or best[tag][0]<min(slack):best[tag]=(min(slack),dst,top,slack)
            if min(slack)<=.002:
                fail[tag+' bound '+str(np.argmin(slack)-len(path))]+=1
                continue
            margins=[]
            for i in [len(targets)-1,0,1,*range(2,len(targets)-1)]:
                v=geom.verify(arm,targets[i],tilt,heading)
                if not(v and v['clear']):fail[tag+' reach '+str(i-len(path))]+=1;break
                margins.append(float(min(v['margins'])))
            if len(margins)==len(path):
                log.update(arm=arm,dest=dst.tolist(),path=[a.tolist()for a in path],peak=top,free=float(free),gap=float(gap),
                    offset=fraction,score=float(score),mesh_drop=drop,floor_margin=pinch-drop,margins=margins,tilt=tilt,heading=heading,yaw=yaw,pinch=pinch,
                    rejects=dict(fail),plan_ms=(perf_counter()-tic)*1000.)
                return arm,path,yaw,pinch,tilt,heading
    log.update(failed=dict(fail),best={k:[float(a),b.tolist(),float(c),d.tolist()]for k,(a,b,c,d)in best.items()})
    raise PlanningError('no single common transport direction')


from unittest.mock import patch
from time import perf_counter
from dataclasses import asdict
from airdive.planner import Stream
from airdive.language import roles as grounding_roles
from airdive.qwen import ACTION

def _execute_relative(env,obs,planner,args,spec,detail):
    """One image, one ordinary grounding call. Reject an unverified transfer before moving."""
    import twin_F, tray_io
    mode,limit,save_frame=args
    meter=twin.motion_eval.Measured(env,obs.arms)
    start=meter.start
    servo=twin.Feedback(meter)
    calls=[]
    detail.update(activated=True,extra_observations=0,query_count=0,source_phrase=spec['source'],
                  reference_phrase=spec['reference'],side=spec['side'],asked_hand=spec['arm'])
    call=None
    try:
        need(env.steps==0 and limit>0,'no initial grounding budget')
        if save_frame:save_frame(0,obs)
        signature=tray_io.frame_id(obs)
        # Keep the original grounding when the source was previously handled by the base planner.
        text=obs.instruction if detail['normalized'] else spec['query']
        label,names=grounding_roles(text)
        need(label=='pick' and len(names)==2,'two grounding expressions required')
        tr=Stream()
        call=dict(instruction=obs.instruction,query=text,at_step=env.steps,frame_sha=signature,expressions=names)
        try:
            detail['query_count']+=1
            prediction=planner.predict(obs.camera.rgb,text,[],tr)
            need(tray_io.frame_id(obs)==signature,'changed sensor array')
            need(prediction is not None and prediction.action=='pick','failed to ground pair')
            need(all(x.lower()=='pick'for x in ACTION.findall(tr.text)),'conflicting action')
            call.update(asdict(prediction))
        finally:
            call.update(asdict(tr))
            call['start_ms']=1000*(call.pop('started')-start)
            calls.append(call)
        tick=perf_counter()
        p,q=bind_metric(obs,prediction,table.Intent('item','reference',text),twin_F,detail)
        detail['metric_ms']=1000*(perf_counter()-tick)
        if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
        import reach620
        geom=reach620.Geometry()
        arm_name,path,yaw,pinch,tilt,heading=calibrated_search(obs,p,q,spec,geom,detail)
        detail['perception_and_ik_ms']=1000*(perf_counter()-tick)
        need(len(path)in (6,7),'unsupported path length')
        need(obs.arms[arm_name].opening>.94,'closed start')
        need(env.max_steps-env.steps>=7*(len(path)+2)+2,'insufficient action budget')
        need(detail['floor_margin']>=.00499,'low pad')
        # The feedback layer must keep the previewed tilt. An unplanned tilt can lower a pad.
        def motion(xyz,opening,phase,tol=.008,dwell=1):
            need(not servo.done,'terminal')
            now=meter.proprio()[arm_name]
            need(np.isfinite(np.r_[xyz,yaw,tilt,heading,now.xyz]).all()and np.linalg.norm(xyz-now.xyz)<.9,'out of working volume')
            entry=dict(phase=phase,arm=arm_name,xyz=xyz.tolist(),yaw=float(yaw),opening=opening,
                       at_step=env.steps,start_ms=(perf_counter()-start)*1000,lean=float(tilt),azimuth=float(heading))
            servo.log.append(entry)
            closing=phase=='grasp'
            if closing:
                widths=entry['widths']=[]
                errors=entry['residuals']=[]
            for i in range(9 if closing else 7):
                servo.done=meter.step(twin.Reach(arm_name,xyz,opening,yaw,tilt,heading))
                state=meter.proprio()[arm_name]
                remaining=float(np.linalg.norm(state.xyz-xyz))
                if closing:
                    widths.append(float(state.opening))
                    errors.append(remaining)
                    entry['confirmed']=supported_plateau(widths,errors)
                if servo.done or (remaining<=tol and i+1>=dwell and (not closing or entry['confirmed'])):break
            entry.update(steps=env.steps-entry['at_step'],actual=state.xyz.tolist(),aperture=float(state.opening),
                         error_m=remaining,end_ms=1000*(perf_counter()-start))
            if not servo.done:need(np.isfinite(remaining)and remaining<=tol,phase+' did not reach the planned pose')
            if closing and not servo.done:need(entry['confirmed'],'no stationary grasp plateau')
            return state
        def act():
            state=motion(path[0],1.,'approach')
            if servo.done:return
            need(state.opening>.94,'approach not open')
            state=motion(path[1],1.,'lower',.004)
            if servo.done:return
            need(state.opening>.94,'gripper obstructed')
            state=motion(path[1],0.,'grasp',.006,3)
            if servo.done:return
            need(.025<state.opening<.985,'unconfirmed closure')
            grip=float(state.opening)
            for j,point in enumerate(path[2:-2]):
                state=motion(point,0.,'lift' if j==0 else 'transport')
                if servo.done:return
                need(.025<state.opening<.985 and abs(state.opening-grip)<.12,'unstable carried aperture')
            state=motion(path[-2],0.,'place',.005)
            if servo.done:return
            need(.025<state.opening<.985 and abs(state.opening-grip)<.12,'lost object before placement')
            state=motion(path[-2],1.,'release',.007,3)
            if servo.done:return
            need(state.opening>.94,'blocked release')
            motion(path[-1],1.,'retract')
        act()
        detail['reason']='native terminal' if servo.done else 'single measured transfer'
    except PlanningError as exc:
        detail['reason']=str(exc)
        if call is not None:call['rejected']=str(exc)
    return dict(result=env.result(),steps=env.steps,budget=env.max_steps,seconds=perf_counter()-start,
                plans=calls,moves=servo.log,first_move_ms=servo.log[0]['start_ms'] if servo.log else None,
                motion=meter.measurement,first_motion_ms=meter.measurement['ms']if meter.measurement else None)

def wrap(base):
    """Leave unrelated instructions on their original execution path."""
    import twin_F,carry
    def wrapped(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
        parse0=twin_F.parse472
        old=parse0(obs.instruction)
        spec=relation_request(obs.instruction,parse0)
        audit=dict(activated=False,normalized=old is None,reason='outside relation scope')
        args=(env,obs,planner,mode,max_plans,save_frame)
        if spec is None or spec['side']not in ('left','right') or carry.relevant(spec):
            return base(*args)
        if old is not None and parse(obs.instruction,parse0) is None:return base(*args)
        def parsed(text):return spec if text==obs.instruction else parse0(text)
        def invoke(e,o,w,a,s):
            need(e is env and o.instruction==obs.instruction and s==spec,'different active instruction')
            return _execute_relative(e,o,w,a,s,audit)
        with patch.object(twin_F,'parse472',parsed),patch.object(twin_F,'_execute472',invoke):
            out=base(*args)
        out['rel742']=audit
        return out
    return wrapped

"""Use only measured jaw positions at the same commanded contact pose."""
def supported_plateau(values, errors):
    if len(values)<3 or len(values)!=len(errors):return False
    if not all(.025<x<.985 for x in values[-3:]):return False
    if not all(0.<=x<=.006 for x in errors[-3:]):return False
    return max(values[-3:])-min(values[-3:])<=.02

