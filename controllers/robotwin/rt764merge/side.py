"""Two frozen-model regions and fitted hammer pose from measured head depth."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from scripts import motion_eval,tick_twin,twin_eval as twin
from airdive.planner import PlanningError,Stream
import upright,shape,pose543 as pose
from language540 import parse
from shape import require,Refuse
from strike import cloud,intersect


def query(planner,obs,request,info,measured,window):
    rgb=obs.camera.rgb
    h,w=rgb.shape[:2]
    for what,name in (('tool',request.source),('workpiece','the '+request.target)):
        trace=Stream();q='grab '+name
        x,y,u,v=bounds=window if what=='tool' else (0,0,w,h)
        image=np.ascontiguousarray(rgb[y:v,x:u])
        view=SimpleNamespace(camera=SimpleNamespace(rgb=image))
        plan=twin.ground(planner,view,q,trace)
        src=list(plan.source) if plan is not None and plan.source is not None else None
        rec=dict(role=what,instruction=obs.instruction,query=q,at_step=0,action='localize',
                 window=bounds,view_sha=sha256(image.tobytes()).hexdigest(),
                 raw_box=src,box=pose.restore(src,bounds,h,w),
                 raw_action=getattr(plan,'action',None))
        rec.update(asdict(trace));rec['start_ms']=(rec.pop('started')-measured.start)*1000
        info.append(rec)


def corroborate(plans,t,b):
    require(len(plans)==2,'missing paired queries')
    for a,desired,wrong in zip(plans,(t.box,b.box),(b.box,t.box)):
        require(a['box'] is not None,'missing region '+a['role'])
        overlap=intersect(a['box'],desired)
        a.update(coverage=overlap,iou=float(twin.overlap(a['box'],desired)))
        require(overlap>.38 and a['iou']>.095 and intersect(a['box'],wrong)<.22,
                'conflicted model region '+a['role'])
    require(twin.overlap(*(a['box'] for a in plans))<.12,'paired regions intersect')


class Ended(Exception):pass


def run(env,obs,planner,request,save_frame):
    measured=motion_eval.Measured(env,obs.arms);moves=[];plans=[]
    trace=dict(request=request.operation,arm_hint=request.arm,source=request.source,destination=request.target,
               hand_changes=0,verification=[],descent_issued=False)
    if save_frame:
        save_frame(0,obs)
        save_frame(1,obs)
    p=cloud(obs.camera);table=obs.table_z
    h,w=p.shape[:2]
    try:
        t,b=shape.measure(p,table)
        window=pose.rectangle(t,h,w)
    except Refuse as e:
        t=b=None;window=(0,0,w,h);trace['refusal']=str(e)

    def move(phase,xyz,opening=0.,turn=0.,lean=0.):
        if upright.move(measured,arm,xyz,opening,t.yaw+turn,lean,phase,moves):
            raise Ended
        return measured.proprio()[arm]

    def observe(phase,cur):
        new=measured.observe();c=cloud(new.camera)
        evidence=dict(stage=phase,aperture=float(cur.opening),wrist=cur.xyz.tolist(),
                      depth_sha=sha256(new.camera.depth.tobytes()).hexdigest())
        trace['verification'].append(evidence)
        f=Path(sys.argv[sys.argv.index('--output')+1]).parent/('observed-'+phase+'.npz')
        with f.open('xb')as target:
            np.savez_compressed(target,**{key:getattr(new.camera,key) for key in ('rgb','depth','K','T')},wrist=cur.xyz)
        evidence['archive_sha']=sha256(f.read_bytes()).hexdigest()
        require(abs(trace['opening']-cur.opening)<.085,'new change in finger spacing')
        if phase=='lift':
            # An elevated handle end is enough to request the side view, never to strike.
            pts=c[np.isfinite(c).all(axis=2)]-cur.xyz
            ax=pts[:,:2]@t.axis;ac=pts[:,:2]@[-t.axis[1],t.axis[0]]
            rear=(ax<-.026)&(ax>-.081)&(abs(ac)<.021)&(abs(pts[:,2])<.058)
            evidence['butt']=int(rear.sum())
            require(evidence['butt']>=9,'no visible lifted handle')
            return
        return pose.refit(c,t,cur.xyz,theta,b.face[2],evidence)

    with ThreadPoolExecutor(max_workers=1) as pool:
        work=pool.submit(query,planner,obs,request,plans,measured,window)
        try:
            if t is None:raise Ended
            trace.update(tool=t.box,block=b.box,heel=t.heel.tolist(),grip=t.grasp.tolist(),target=b.face.tolist(),
                         sole=t.radius,rim_error=t.shell_error,rim_points=len(t.shell),width=t.width,cap=b.radius)
            arm,high,theta=pose.geometry(p,t,b,table,{k:v.xyz for k,v in obs.arms.items()},request.arm)
            trace.update(arm=arm,high=high.tolist(),delta=theta)
            move('approach',high,1.)
            work.result()
            corroborate(plans,t,b)
            move('lower',t.grasp,1.)
            samples=[];trace['closure']=[]
            for rep in range(5):
                cur=move('grasp',t.grasp)
                samples.append((cur.xyz.tolist(),float(cur.opening)))
                record=dict(xyz=cur.xyz.tolist(),aperture=float(cur.opening),attempt=rep+1)
                trace['closure'].append(record)
                require(moves[-1]['steps']==1,'nonstationary close')
                record['stable']=pose.closure(samples,t.grasp,t.width)
                if record['stable']:break
            require(record['stable'],'no stable close')
            trace['opening']=float(cur.opening)
            cur=move('lift',high);observe('lift',cur)
            cur=move('side1',high,0.,theta*.5)
            require(abs(trace['opening']-cur.opening)<.085,'opening changed during rotation')
            cur=move('side2',high,0.,theta)
            fit=observe('side2',cur)
            lean=0.
            for i in range(2):
                if abs(fit.pitch)<=.13:break
                lean-=float(np.clip(fit.pitch,-.38,.38))
                require(abs(lean)<=.76,'large wrist correction')
                stage='level'+str(i)
                cur=move(stage,high,0.,theta,lean);fit=observe(stage,cur)
            require(abs(fit.pitch)<=.13,'cannot level working face')
            far=cur.xyz+b.face-fit.heel
            far[2]=high[2]
            pose.safe_arc(p,t,b,cur.xyz,far,theta,theta,table)
            cur=move('transfer',far,0.,theta,lean)
            fit=observe('transfer',cur)
            require(abs(fit.pitch)<=.13 and np.linalg.norm(fit.heel[:2]-b.face[:2])<.026,
                    'lost alignment in transfer')
            hover=cur.xyz+b.face-fit.heel+[0.,0.,.036]
            require(np.linalg.norm(hover[:2]-b.face[:2])>b.radius+.045,'hand too close to target')
            pose.safe_arc(p,t,b,cur.xyz,hover,theta,theta,table)
            cur=move('hover',hover,0.,theta,lean)
            fit=observe('hover',cur)
            gap=float(fit.heel[2]-b.face[2]);err=float(np.linalg.norm(fit.heel[:2]-b.face[:2]))
            trace.update(gap=gap,offset_xy=err)
            require(.024<gap<.049 and abs(fit.pitch)<.13,'unsafe hover pose')
            require(err+t.radius+t.shell_error+.004<b.radius,'insufficient impact margin')
            down=cur.xyz-[0.,0.,gap+.002]
            pose.safe_arc(p,t,b,cur.xyz,down,theta,theta,table)
            trace['descent_issued']=True
            move('impact',down,0.,theta,lean)
            trace['no_native_after_impact']=True
        except Ended:pass
        except (Refuse,PlanningError) as e:trace['refusal']=str(e)
        finally:work.result()
    hashes={k:sha256(Path(m.__file__).read_bytes()).hexdigest()for k,m in [('controller_sha',twin),('measurement_sha',motion_eval),('geometry_sha',shape),('pose_sha',pose)]}
    return dict(result=env.result(),steps=env.steps,budget=env.max_steps,seconds=perf_counter()-measured.start,plans=plans,moves=moves,
                first_move_ms=moves[0]['start_ms']if moves else None,motion=measured.measurement,first_motion_ms=measured.measurement['ms']if measured.measurement else None,
                **hashes,recovery_route='strike',interface543='head_relocalize',evidence543=trace,recovery_sha=sha256(Path(__file__).read_bytes()).hexdigest())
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
