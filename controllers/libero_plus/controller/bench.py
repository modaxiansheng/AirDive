"""Static single-camera policy. Online model replies are never replayed."""
from scripts.audit_rim import software_renderer
software_renderer()
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl,os,sys,traceback,shutil,json,time
import numpy as np,cv2
from pathlib import Path
from hashlib import sha256
from scripts import plus_refined as ref,plus_rules as base,check_plus_inputs,plus_stratified
from airdive.adapters import libero
from airdive.run import write
from plan import steps,read,uid,digest,manifest
from offline import server
from rewrite import simplify
import strategy,pots
cv2.setNumThreads(1)
def idle():
    while True:
        if Path('pause').exists():raise SystemExit('paused at trial boundary')
        avail=int(next(k for k in Path('/proc/meminfo').read_text().splitlines() if k.startswith('MemAvailable:')).split()[1])
        pressure=float(Path('/proc/pressure/cpu').read_text().split()[1].split('=')[1])
        if (avail>10*1024**2 and os.getloadavg()[0]<.60*os.cpu_count() and pressure<8
            and shutil.disk_usage('.').free>3*1024**3):return
        print('waiting for local capacity',time.strftime('%T'),round(pressure,2),round(os.getloadavg()[0],1))
        time.sleep(20)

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

def main():
    cfg=manifest()
    token=digest('manifest.json')
    assert token==Path('manifest.sha256').read_text().split()[0] and cfg==read('manifest.json')
    assert os.nice(0)==19 and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['LP_NUM_THREADS']=='2'
    if any(Path('errors').glob('*.json')):raise RuntimeError('Review saved exception before resuming')
    idle()
    for label,root in [('dev',Path('.')),('new',Path('holdout'))]:
        plus_stratified.jobs=lambda:cfg['schedule'][label]
        assert check_plus_inputs.check()==read(root/'inputs.json')
    if '--check' in sys.argv:print('verified all 560 jobs');return
    start=time.time_ns()
    idle()
    t=time.perf_counter()
    with server() as (info,model),ref.skills():
        warmup=time.perf_counter()-t
        assert info==read('server.json')
        write(Path('starts')/(str(start)+'.json'),dict(model=info,config=token,server_setup_s=warmup,start=start))
        requests=0;launched=0
        for label,i,job,dst in steps(cfg):
            fp=Path('evidence')/(uid(job)+'.npz')
            if dst.exists():
                r=read(dst)
                assert r['config']==token and r['job']==job and digest(fp)==r['archive']
                continue
            if fp.exists() or fp.with_suffix('.tmp').exists():raise RuntimeError('Unpaired archive')
            idle()
            if not i%10:assert manifest()==cfg and digest('manifest.json')==token
            print('START',label,i,uid(job),time.strftime('%T'))
            try:
                r,arrays=evaluate(job,model)
                if r['model']:
                    assert r['model']['model']==info['model']
                    requests+=1
                launched+=1
                with fp.with_suffix('.tmp').open('xb') as f:np.savez_compressed(f,**arrays)
                fp.with_suffix('.tmp').replace(fp)
                r.update(index=i,label=label,config=token,archive=digest(fp),start=start,
                    server_request_index=requests if r['model'] else None,launch_index=launched)
                write(dst,r)
                print('DONE',label,i,r['result']['success'],r['steps'],r['holds'],r['failure'],time.strftime('%T'))
            except Exception:
                write(Path('errors')/(str(time.time_ns())+'.json'),dict(job=job,label=label,error=traceback.format_exc()))
                raise
if __name__=='__main__':
    with open('bench.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
