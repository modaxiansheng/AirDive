"""Scoped per-episode native RoboTwin adapter. No queue, model fetch or auto-execution."""
from pathlib import Path
from unittest.mock import patch
from time import perf_counter
from hashlib import sha256
import json,numpy as np
from airdive.adapters import robotwin
from airdive.planner import PlanningError
from scripts import motion_eval
from paired_io import ARMS,BothTicks
import lateral_pair as pair
import self_view,factor
import integrated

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

def route(text):
    if pair.eligible(text):return 'two_body_flank'
    return integrated.route(text)

def rollout(env,obs,planner,mode='stream',max_plans=2,save_frame=None):
    start=perf_counter()
    if route(obs.instruction)!='two_body_flank':
        return integrated.rollout(env,obs,planner,mode,max_plans,save_frame)
    trace={};moves=[];t=BothTicks()
    with t.measure(),patch.object(robotwin,'_action',pair.command16):
        meter=motion_eval.Measured(env,obs.arms)
        meter.start=start
        try:
            if env.steps or env.max_steps<12:raise PlanningError('invalid start or step budget')
            if save_frame:save_frame(0,obs)
            calibrated=calibration()
            view,details=factor.snapshot(obs,adapt=True)
            trace.update(candidate_ms=1000*(perf_counter()-start),columns=details)
            checked,near=self_view.remove(obs,view,calibrated)
            trace.update(hand_evidence=near)
            route_plan=pair.plan(obs,checked)
            trace.update(accepted=route_plan.evidence,matched=route_plan.matched)
            seq=pair.commands(route_plan,obs.arms,step_limit=env.max_steps)
            phase,target=next(seq)
            while True:
                t0=1000*(perf_counter()-start)
                stopped=meter.step(target)
                state=meter.proprio()
                pos=np.array([state[k].xyz for k in ARMS])
                goal=np.array([v.xyz for v in target.hands])
                moves.append(dict(phase=phase,arms=list(ARMS),actual=pos.tolist(),xyz=goal.tolist(),
                                  requested_opening=[v.opening for v in target.hands],
                                  opening=[state[k].opening for k in ARMS],yaw=[v.yaw for v in target.hands],
                                  error_m=np.linalg.norm(pos-goal,axis=1).tolist(),step=env.steps,
                                  start_ms=t0,end_ms=1000*(perf_counter()-start)))
                if stopped:
                    trace['terminal_step']=env.steps
                    break
                try:phase,target=seq.send(state)
                except StopIteration:
                    trace['program_completed']=True
                    break
        except PlanningError as exc:
            trace['rejected']=str(exc)
        record=dict(result=env.result(),steps=env.steps,budget=env.max_steps,first_motion_ms=meter.measurement['ms']if meter.measurement else None,
                    motion=meter.measurement,moves=moves,plans=[],seconds=perf_counter()-start,calibration_sha=HOME_DIGEST,
                    recovery_route='two_body_flank',geometry=trace,controller_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                    evidence='geometry with open-hand reference, no VLM requested')
    record['terminal_hand_openings']={k:float(v.opening) for k,v in env.proprio().items()}
    record['first_move_ms']=moves[0]['start_ms']if moves else None
    result=t.attach(record)
    result['tick_commands_arms']=['left','right']
    return result
