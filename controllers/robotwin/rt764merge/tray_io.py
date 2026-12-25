"""One RGB-D frame, two independent grounding requests, coupled native commands."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os, numpy as np
from airdive.adapters import robotwin
from airdive.planner import PlanningError,Stream
from airdive.qwen import ACTION
from airdive.language import roles
from scripts import twin_eval as twin, motion_eval
import paired_io, tray, estimate
from paired import need, HANDS

def frame_id(obs):
    h=sha256()
    for value in [obs.camera.rgb,obs.camera.depth,obs.camera.K,obs.camera.T,obs.table_z]:
        need(value is not None,'missing registered RGB-D')
        a=np.asarray(value)
        need(a.dtype.kind in 'iuf','unexpected sensor data type')
        h.update(str((a.shape,a.dtype)).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()

def ask(obs,planner,prompt,key,start,plans):
    op,nouns=roles(prompt)
    need(op=='pick' and len(nouns)==2,'unsupported grounding request')
    tr=Stream()
    plan=dict(instruction=obs.instruction,query=prompt,expressions=nouns,at_step=0,frame_sha=key)
    try:
        pred=twin.ground(planner,obs,prompt,tr)
        need(frame_id(obs)==key,'observation changed during grounding')
        need(pred is not None and pred.action=='pick','no pick grounding')
        # FrozenQwen derives action from the instruction, even with a conflicting decoded verb.
        need(all(x.lower()=='pick'for x in ACTION.findall(tr.text)),'conflicting decoded action')
        plan.update(asdict(pred))
        return plan
    finally:
        plan.update(asdict(tr))
        plan['start_ms']=1000*(plan.pop('started')-start)
        plans.append(plan)

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None,*,start=None):
    start=perf_counter() if start is None else start
    prompts=tray.instructions(obs.instruction)
    plans=[];moves=[];trace={}
    ticks=paired_io.BothTicks()
    with ticks.measure(),patch.object(robotwin,'_action',paired_io.action):
        meter=motion_eval.Measured(env,obs.arms)
        meter.start=start
        try:
            need(prompts is not None and len(prompts)==2,'unsupported dual transfer')
            need(env.steps==0 and env.max_steps>=11 and max_plans>=2,'insufficient episode or query budget')
            if save_frame:save_frame(0,obs)
            key=trace['frame_sha']=frame_id(obs)
            replies=[ask(obs,planner,q,key,start,plans)for q in prompts]
            need(env.steps==0 and key==frame_id(obs),'observation advanced before action')
            if 'RTROOT'not in os.environ:os.environ['RTROOT']=os.environ['ROBOTWIN_ROOT']
            import reach620
            path,yaw,margin=tray.preview(obs,replies,reach620.Geometry())
            trace.update(plan_ms=(perf_counter()-start)*1000,min_ik_margin=margin,
                         requested_commands=sum(k for _,_,_,k in path))
            seq=tray.commands(path,yaw,env.max_steps,obs.arms)
            phase,target=next(seq)
            while True:
                begin=1000*(perf_counter()-start)
                done=meter.step(target)
                state=meter.proprio()
                actual=np.stack([state[h].xyz for h in HANDS])
                goals=np.stack([v.xyz for v in target.hands])
                moves.append(dict(phase=phase,step=env.steps,arms=list(HANDS),actual=actual.tolist(),xyz=goals.tolist(),
                                  opening=[float(state[h].opening) for h in HANDS],requested_opening=[v.opening for v in target.hands],
                                  yaw=[v.yaw for v in target.hands],error_m=np.linalg.norm(actual-goals,axis=1).tolist(),
                                  start_ms=begin,end_ms=1000*(perf_counter()-start)))
                if done:
                    trace['terminal_step']=env.steps
                    break
                try:phase,target=seq.send(state)
                except StopIteration:
                    trace['program_completed']=True
                    break
        except PlanningError as exc:trace['rejected']=str(exc)
    record=dict(result=env.result(),steps=env.steps,budget=env.max_steps,seconds=perf_counter()-start,
                first_motion_ms=meter.measurement['ms']if meter.measurement else None,motion=meter.measurement,
                first_move_ms=moves[0]['start_ms']if moves else None,moves=moves,plans=plans,geometry=trace,
                terminal_hand_openings={k:float(v.opening)for k,v in env.proprio().items()},
                recovery_route='two_sources_one_support',visual_model_calls=len(plans),
                grounding_requests=sum(len(p['expressions'])for p in plans),tick_commands_arms=list(HANDS),
                component_hashes={Path(p).name:sha256(Path(p).read_bytes()).hexdigest()for p in
                                  [__file__,paired_io.__file__,tray.__file__,estimate.__file__,motion_eval.__file__]})
    return ticks.attach(record)
