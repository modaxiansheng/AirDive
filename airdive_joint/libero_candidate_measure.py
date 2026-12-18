"""Comparable physical telemetry for all paced candidates including the reference."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np

from airdive_v2.planner import Planner
from . import libero_overlap as original, libero_pose_guard as pose

variants = {'pose': pose}


def metrics(row,origin,steps,checks,images,sha):
    if len(steps)!=row['steps'] or len(steps)>row['budget']:
        raise RuntimeError("incomplete physical trace")
    n=row['source_prefix']['prefix_steps']
    verified = bool(checks and images and checks[0]['step']==images[0]['step']==n)
    row['post_prefix_rgbd'] = verified if n else None
    if not hasattr(original, 'preview_fallback'):
        if n and not (n == len(steps) and row['result']['success']) and (
                not checks or not images or checks[0]['step'] != n):
            raise RuntimeError("prefix not followed by fresh visual verification")
    elif n and not verified and not (n==len(steps) and (row['result']['success'] or row['failure'])):
        raise RuntimeError("prefix not followed by fresh visual verification")
    key='model' if row['model_used_for_dispatch'] else 'shadow_model'
    if not row.get('model_ran') or not isinstance(row[key],dict) or 'model_ms' not in row[key]:
        raise RuntimeError("live model response missing")
    commands=[None]*len(steps)
    for m in row['moves']:
        for i in range(m['at_step'],m['at_step']+m['steps']):
            if commands[i] is not None:
                raise RuntimeError("overlapping physical commands")
            commands[i]=m
    if commands.count(None)!=row['holds']:
        raise RuntimeError("incorrect hold accounting")
    target=np.array(row['moves'][0]['xyz']) if row['moves'] else None
    last=origin
    path=0.
    track=[]
    for i,((a,b,xyz),move) in enumerate(zip(steps,commands),1):
        delta=float(np.linalg.norm(xyz-last))*1e3
        path+=delta
        gain=None if target is None else float(np.linalg.norm(target-origin)-np.linalg.norm(target-xyz))*1e3
        track.append([i,a,b,*xyz.tolist(),delta,float(np.linalg.norm(xyz-origin))*1e3,path,
                      gain,move["phase"] if move else "hold"])
        last=xyz
    windows={}
    for cut in (100,250,500):
        measured=[a for a in track if a[2]<=cut]
        z=measured[-1] if measured else None
        windows[str(cut)]=dict(count=len(measured),net_mm=z[7] if z else 0.,
                              path_mm=z[8] if z else 0.,first_target_gain_mm=z[9] if z else 0.)
    row.update(native_sha=sha,visual_checks=checks,overhead_renders=images,
               prefix_gap_ms=(track[n][2]-track[n-1][2]) if 0<n<len(track) else None,
               second_feedback_ms=(track[1][2] if len(track)>1 else None),
               first_feedback_gap_ms=track[1][2]-track[0][2] if len(track)>1 else None,
               first_phase=commands[0]['phase'] if commands and commands[0] else 'hold_or_none',
               early_motion=windows,
               trace=dict(origin_m=origin.tolist(),columns=['step','native_start_ms','feedback_ms',
                          'x_m','y_m','z_m','delta_mm','net_mm','path_mm','first_target_gain_mm','phase'],
                          values=track))
    return row


def measure(job,planner,pace,*,registry,dispatch,variant):
    native=sha256()
    base_clock=original.evaluate.Clock
    assess=original.assess
    render=original.native_eval.overhead
    steps=[]
    checks=[]
    images=[]
    current=None
    class TraceClock(base_clock):
        def __init__(self,*args,**kw):
            nonlocal current
            super().__init__(*args,**kw)
            current=self

        def step(self,action):
            native.update(action.tobytes())
            raw=super().step(action)
            returned=(perf_counter()-self.start)*1000
            steps.append(((self.last-self.start)*1e3,returned,raw[0]["robot0_eef_pos"].copy()))
            return raw

    def capture(env,obs,**kw):
        begin=(perf_counter()-current.start)*1000
        index=env.steps
        out=render(env,obs,**kw)
        images.append(dict(step=index,begin_ms=begin,end_ms=(perf_counter()-current.start)*1000))
        return out

    def scan(obs,env,text):
        t=(perf_counter()-current.start)*1000
        index=env.steps
        direct=None
        try:
            direct,evidence=assess(obs,env,text)
            return direct,evidence
        finally:
            checks.append(dict(step=index,begin_ms=t,end_ms=(perf_counter()-current.start)*1000,
                               approved=direct))

    with ExitStack() as stack:
        stack.enter_context(patch.object(original.evaluate,'Clock',TraceClock))
        stack.enter_context(patch.object(original,'assess',scan))
        for module in (original.native_eval,original.view,original.groceries,original.compound):
            if module.overhead is not render:
                raise RuntimeError("unexpected sensor binding")
            stack.enter_context(patch.object(module,'overhead',capture))
        module=variants[variant]
        row=module.episode(job,planner,pace,registry=registry,dispatch=dispatch)
    row['candidate']=variant
    row.setdefault('source_prefix',{'step':False,'prefix_steps':0})
    row.setdefault('same_step_reuse',0)
    return metrics(row,current.origin,steps,checks,images,native.hexdigest())


def run_base(job,planner,pace,*,registry,dispatch,variant):
    if job.get('variant')!='base' or registry!='transfer' or dispatch!='overlap':
        raise ValueError('expected transfer overlap Base')
    if (not pace or type(planner) is not Planner or planner.proc.poll() is not None
        or not planner.info.get('ready') or not planner.info.get('gpu')
        or 'qwen3.5-4b' not in planner.info['model'].lower()):
        raise RuntimeError('a live Qwen3.5-4B worker is required')
    return measure(job,planner,pace,registry=registry,dispatch=dispatch,variant=variant)


def fingerprint(base,registry,dispatch,*,variant):
    h=sha256(bytes.fromhex(variants[variant].fingerprint(base,registry,dispatch)))
    h.update(variant.encode()+b'\0'+Path(__file__).read_bytes())
    h.update(Path(pose.stride.first.source.__file__).read_bytes())
    return h.hexdigest()
