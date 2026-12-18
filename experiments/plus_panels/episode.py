"""Native, paced evaluation with a single text request on zero-step refusal."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import time

import numpy as np

from airdive.adapters import libero
from scripts import plus_rules as base
from . import strategy, pots
from .rewrite import simplify


class Trace(base.evaluate.Clock):
    def __init__(self,env):
        self.ticks=[];self.waiting=False
        super().__init__(env,True)
    def step(self,action):
        before=np.asarray(action,dtype=np.float64).copy()
        raw=super().step(action)
        self.ticks.append([(self.last-self.start)*1000,(time.perf_counter()-self.start)*1000,
                           self.waiting,*raw[0]['robot0_eef_pos'].tolist(),*before.tolist(),*raw[0]['robot0_gripper_qpos'].tolist()])
        return raw
def hold(servo,clock,future):
    env=servo.env
    clock.waiting=True
    while not future.done() and not servo.done:
        raw,_,done,_=env._env.step(np.array([0.]*6+[-1.]))
        env._raw=libero._sensors(raw,env._wrapped_images)
        env.steps+=1
        env._success=bool(done)
        servo.done=env._success or env.steps>=env.max_steps
    clock.waiting=False
    return future.result()
def evaluate(job,model):
    t=time.perf_counter()
    env=libero.make(**job)
    try:
        obs=env.reset()
        reset_s=time.perf_counter()-t
        assert env.variant=='plus' and env._wrapped_images
        from OpenGL import GL
        renderer=(GL.glGetString(GL.GL_RENDERER) or b'').decode()
        assert 'llvmpipe' in renderer
        cam=obs.camera
        first_rgb=np.array(cam.rgb,copy=True)
        image=sha256(b''.join(x.tobytes() for x in (cam.rgb,cam.depth,cam.K,cam.T))).hexdigest()
        state=sha256(env._env.get_sim_state().tobytes()).hexdigest()
        original=obs.instruction
        moves=[];route=[];retry=[];events=[]
        selected=failure=decision=call_ms=ready_ms=None
        with ThreadPoolExecutor(max_workers=1) as pool:
            clock=Trace(env)
            env._env.step=clock.step
            servo=base.evaluate.Servo(env,clock.start,moves)
            text=strategy.command(original)
            obs=replace(obs,instruction=text)
            try:
                selected,failure=strategy.dispatch(obs,servo,route,events,pots)
                if failure=='no applicable skill' and env.steps==0 and not moves and not servo.done:
                    assert route==base.evaluate.ranked(None)
                    call_ms=1000*(time.perf_counter()-clock.start)
                    decision=hold(servo,clock,pool.submit(simplify,text,model))
                    ready_ms=1000*(time.perf_counter()-clock.start)
                    if servo.done:failure='hold exhausted budget' if not env._success else None
                    elif not decision['reason']:
                        obs=replace(env.observe(),instruction=decision['command'])
                        selected,failure=strategy.dispatch(obs,servo,retry,events,pots)
            except base.PlanningError as exc:failure=str(exc)
        end=time.perf_counter()
        holds=sum(tick[2] for tick in clock.ticks)
        assert len(clock.ticks)==env.steps==holds+sum(m['steps'] for m in moves)<=env.max_steps
        assert not clock.intervals or min(clock.intervals)>=.04995
        result=env.result()
        final_rgb=env.observe().camera.rgb
        report=dict(job=job,renderer=renderer,image=image,state=state,original=original,normalized=text,selected=selected,
          instruction=obs.instruction,route=route,retry=retry,failure=failure,model=decision,call_ms=call_ms,ready_ms=ready_ms,
          holds=holds,moves=moves,steps=env.steps,budget=env.max_steps,origin=clock.origin.tolist(),
          first_command_ms=moves[0]['start_ms'] if moves else None,first_motion_ms=clock.first,
          events=events,reset_s=reset_s,policy_s=end-clock.start,full_s=end-t,result=result)
        return report,dict(ticks=np.asarray(clock.ticks,dtype='<f8').reshape(-1,15),start=first_rgb,finish=final_rgb,
                           depth=cam.depth,K=cam.K,T=cam.T)
    finally:env.close()
