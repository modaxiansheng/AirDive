"""A guarded tip-up lift. No object identifiers or simulator state are passed to the decision."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from airdive.planner import PlanningError,Stream
from scripts import motion_eval,tick_twin,twin_eval as twin
import semantic,align
from language540 import parse
import bottle540 as geo
from bottle540 import need

def move(env,arm,p,opening,yaw,lean,phase,log):
    before=env.steps;start=(perf_counter()-env.start)*1000
    previous=env.proprio()[arm]
    need(np.isfinite(p).all()and np.linalg.norm(p-previous.xyz)<.60,'waypoint unsupported')
    event=dict(phase=phase,arm=arm,xyz=p.tolist(),opening=opening,yaw=yaw,lean=lean,
               at_step=before,start_ms=start)
    log.append(event);stale=0
    for _ in range(6):
        need(env.steps<env.max_steps,'step budget')
        done=env.step(twin.Reach(arm,p,opening,yaw,lean,yaw))
        now=env.proprio()[arm];err=float(np.linalg.norm(now.xyz-p))
        event.update(actual=now.xyz.tolist(),error_m=err,aperture=float(now.opening),
                     steps=env.steps-before,end_ms=(perf_counter()-env.start)*1000)
        if done or err<.006:return done
        stale=stale+1 if np.linalg.norm(now.xyz-previous.xyz)<.001 else 0
        if stale>=2:break
        previous=now
    need(err<.014 and phase in ('approach','carry','orient'),'stalled '+phase)
    return False

def execute(env,obs,request,planner,mode,save_frame):
    measured=motion_eval.Measured(env,obs.arms);log=[];plans=[]
    trace=Stream()
    query='grab '+request.source
    info=dict(instruction=obs.instruction,query=query,at_step=0,action='lift_upright',arm_hint=request.arm)
    if save_frame:save_frame(0,obs)
    with ThreadPoolExecutor(max_workers=1)as pool:
        future=pool.submit(twin.ground,planner,obs,query,trace)
        try:
            candidates=geo.geometry(obs)
            info['bodies']=len(candidates)
            need(len(candidates)==1,'ambiguous or missing bottle geometry')
            b=candidates[0]
            arm=geo.choose(request,b,obs.arms)
            info.update(arm=arm,axis=b.axis.tolist(),height=b.width,length=b.length,profile=b.profile,
                        measured_box=list(b.box),xy=b.xy.tolist())
            path,info["alignment"]=align.rotate_path(obs,b,arm,geo.waypoints(obs,b,arm))
            reference=None
            for phase,xyz,opening,lean,yaw in path:
                if phase==('lower'if mode=='stream'else'approach'):
                    plan=future.result()
                    need(plan is not None and plan.action=='lift','no affirmative source localization')
                    info.update(box=list(plan.source),iou=float(twin.overlap(plan.source,b.box)))
                    need(info['iou']>.26,'source and geometry disagree')
                if move(measured,arm,xyz,opening,yaw,lean,phase,log):break
                if phase=='grasp':
                    reference=measured.proprio()[arm].opening
                    need(.45*b.width/.09<reference<min(.97,1.24*b.width/.09),'implausible grasp opening')
                if reference is not None and phase!='grasp':
                    cur=measured.proprio()[arm]
                    need(abs(cur.opening-reference)<.20,'changed grasp opening')
                    if phase=='lift':
                        raised=measured.observe()
                        info['check_reads']=1
                        ends=geo.held(raised,b,cur.xyz)
                        info['visible_ends']=ends
                        need(min(ends)>=8 and sum(ends)>=50,'cannot confirm lifted body')
        except PlanningError as e:info['rejected']=str(e)
        finally:
            future.result()
            info.update(asdict(trace));info['start_ms']=(info.pop('started')-measured.start)*1000
            plans.append(info)
    hashes={key:sha256(Path(module.__file__).read_bytes()).hexdigest()for key,module in [('controller_sha',twin),('measurement_sha',motion_eval),('geometry_sha',geo)]}
    return dict(result=env.result(),steps=env.steps,budget=env.max_steps,
        seconds=perf_counter()-measured.start,plans=plans,moves=log,
        first_move_ms=log[0]['start_ms']if log else None,motion=measured.measurement,
        first_motion_ms=measured.measurement['ms']if measured.measurement else None,
        **hashes,recovery_route='tip_up',alignment_sha=sha256(Path(align.__file__).read_bytes()).hexdigest(),interface545='observed_upright',
        recovery_sha=sha256(Path(__file__).read_bytes()).hexdigest())

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    request=parse(obs.instruction)
    if request is None or request.operation!='upright':
        return semantic.rollout(env,obs,planner,mode,max_plans,save_frame)
    if max_plans<1:raise ValueError('no planning allowance')
    ticks=tick_twin.Ticks()
    with ticks.measure():out=execute(env,obs,request,planner,mode,save_frame)
    return ticks.attach(out)

def main():
    twin.cv2.setNumThreads(1)
    with patch.object(twin.robotwin,'_action',twin.action),patch.object(twin.run,'rollout',rollout):
        twin.run.main()
