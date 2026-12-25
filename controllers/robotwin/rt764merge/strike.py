from close542 import judge
"""Observations and hand proprioception only. Separate two object queries and matched geometry."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from scripts import motion_eval,tick_twin,twin_eval as twin
from airdive.planner import PlanningError,Stream
import upright,shape
from language540 import parse
from shape import require,Refuse

def cloud(cam):
    d=cam.depth;y,x=np.indices(d.shape)
    p=np.stack((x,y,np.ones_like(x)),axis=-1)@(cam.T[:3,:3]@np.linalg.inv(cam.K)).T*d[:,:,None]+cam.T[:3,3]
    p[~np.isfinite(d)|(d<.01)]=np.nan
    return p

def intersect(a,b):
    a,b=np.asarray(a),np.asarray(b)
    patch=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(patch/np.prod(b[2:]-b[:2]))

def query(planner,obs,request,info,measured):
    for what,name in (('tool',request.source),('workpiece','the '+request.target)):
        trace=Stream();q='grab '+name
        plan=twin.ground(planner,obs,q,trace)
        rec=dict(role=what,instruction=obs.instruction,query=q,at_step=0,action='localize',
                 box=list(plan.source)if plan is not None and plan.source is not None else None,
                 raw_action=getattr(plan,'action',None))
        rec.update(asdict(trace));rec['start_ms']=(rec.pop('started')-measured.start)*1000
        info.append(rec)

def run(env,obs,planner,request,save_frame):
    measured=motion_eval.Measured(env,obs.arms);moves=[];plans=[]
    trace=dict(request=request.operation,arm_hint=request.arm,source=request.source,destination=request.target,
               hand_changes=0,verification=[],descent_issued=False)
    if save_frame:
        save_frame(0,obs)
        save_frame(1,obs)
    with ThreadPoolExecutor(max_workers=1)as pool:
        work=pool.submit(query,planner,obs,request,plans,measured)
        try:
            p=cloud(obs.camera)
            t,b=shape.measure(p,obs.table_z)
            trace.update(tool=t.box,block=b.box,heel=t.heel.tolist(),grip=t.grasp.tolist(),target=b.face.tolist(),
                         sole=t.radius,rim_error=t.shell_error,rim_points=len(t.shell),width=t.width,cap=b.radius)
            arm,wps=shape.path(p,obs.table_z,t,b,{k:v.xyz for k,v in obs.arms.items()},request.arm)
            trace.update(arm=arm,points={k:v.tolist()for k,v in wps.items()})
            for phase,xyz in wps.items():
                if phase=='lower':
                    work.result()
                    require(len(plans)==2,'missing paired queries')
                    for a,desired,wrong in zip(plans,(t.box,b.box),(b.box,t.box)):
                        require(a['box'] is not None,'missing region '+a['role'])
                        overlap=intersect(a['box'],desired)
                        a.update(coverage=overlap,iou=float(twin.overlap(a['box'],desired)))
                        require(overlap>.38 and a['iou']>.095 and intersect(a['box'],wrong)<.22,
                                'conflicted model region '+a['role'])
                    require(twin.overlap(*(a['box'] for a in plans))<.12,'paired regions intersect')
                opening=1. if phase in ('approach','lower')else 0.
                if phase=='impact':trace['descent_issued']=True
                if phase=='grasp':
                    samples=[]; trace['closure']=[]
                    for repetition in range(3):
                        done=upright.move(measured,arm,xyz,opening,t.yaw,0.,phase,moves)
                        cur=measured.proprio()[arm]
                        samples.append((cur.xyz.tolist(),float(cur.opening)))
                        decision=judge(samples,xyz,t.width)
                        trace['closure'].append(dict(xyz=cur.xyz.tolist(),aperture=float(cur.opening),decision=decision,attempt=repetition+1))
                        if done:break
                        require(moves[-1]['steps']==1,'nonstationary close')
                        require(not decision.startswith('stop'),decision)
                    if done:break
                    require(decision=='allow guarded lift','no stable close')
                    trace['opening']=float(cur.opening)
                    require(.45*t.width/.09<cur.opening<1.8*t.width/.09,'hand opening inconsistent with shaft')
                else:
                    if upright.move(measured,arm,xyz,opening,t.yaw,0.,phase,moves):break
                    cur=measured.proprio()[arm]
                if phase in ('lift','transfer','hover'):
                    require(abs(trace['opening']-cur.opening)<.085,'new change in finger spacing')
                    new=measured.observe();c=cloud(new.camera)
                    evidence=dict(stage=phase,aperture=float(cur.opening),wrist=cur.xyz.tolist(),
                                  depth_sha=sha256(new.camera.depth.tobytes()).hexdigest())
                    trace['verification'].append(evidence)
                    import sys
                    f=Path(sys.argv[sys.argv.index('--output')+1]).parent/('observed-'+phase+'.npz')
                    with f.open('xb')as target:
                        np.savez_compressed(target,**{key:getattr(new.camera,key) for key in ('rgb','depth','K','T')},wrist=cur.xyz)
                    evidence['archive_sha']=sha256(f.read_bytes()).hexdigest()
                    evidence['rim_end_claw']=shape.confirm(c,t,cur.xyz,xyz,b)
                    if phase=='hover':
                        # Measured patch alignment is checked again just before the vertical strike.
                        shift=cur.xyz-t.grasp;toe=t.heel+shift
                        residual=float(np.linalg.norm(toe[:2]-b.face[:2]))
                        evidence['offset_xy']=residual
                        require(residual+t.radius+t.shell_error+.004<b.radius,'insufficient impact margin')
                        require(.024<toe[2]-b.face[2]<.049,'wrong hover height')
                if phase=='impact':trace['no_native_after_impact']=True
        except (PlanningError,Refuse)as e:trace['refusal']=str(e)
        finally:work.result()
    hashes={k:sha256(Path(m.__file__).read_bytes()).hexdigest()for k,m in [('controller_sha',twin),('measurement_sha',motion_eval),('geometry_sha',shape)]}
    return dict(result=env.result(),steps=env.steps,budget=env.max_steps,seconds=perf_counter()-measured.start,plans=plans,moves=moves,
                first_move_ms=moves[0]['start_ms']if moves else None,motion=measured.measurement,first_motion_ms=measured.measurement['ms']if measured.measurement else None,
                **hashes,recovery_route='strike',interface542='stable_strike',evidence542=trace,recovery_sha=sha256(Path(__file__).read_bytes()).hexdigest())

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    req=parse(obs.instruction)
    if req is None or req.operation!='tool_strike' or req.target!='block':
        return upright.rollout(env,obs,planner,mode,max_plans,save_frame)
    if max_plans!=2 or mode!='stream':raise ValueError('two observations of distinct entities expected')
    ticks=tick_twin.Ticks()
    with ticks.measure():out=run(env,obs,planner,req,save_frame)
    return ticks.attach(out)

def main():
    twin.cv2.setNumThreads(1)
    with patch.object(twin.robotwin,'_action',twin.action),patch.object(twin.run,'rollout',rollout):
        twin.run.main()
