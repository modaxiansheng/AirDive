"""One execution. Same reset, sensors, controllers and scoring as study/run.py, plus LIBERO-PRO and the Local arm."""
from prepare import *
from scripts.audit_rim import software_renderer
software_renderer()
import soft,cv2,numpy as np
import random,sys,traceback,time,shutil
from contextlib import nullcontext
from unittest.mock import patch
from scripts.extended_libero import extended_libero
from airdive.adapters import libero
from airdive_v3 import view
import sensor,score_only,skill,rule
from faults import EnvFault
from time import perf_counter as clock
cv2.setNumThreads(1)
sha=lambda b:hashlib.sha256(b).hexdigest()
CODE=digest(C/'code.sha256')
TOP='DWM';HOLD=read(C/'plan.json')['actions'];assert len(HOLD)==50

def trace(a,ret):return np.r_[a,ret[0]['robot0_eef_pos'],ret[0]['robot0_gripper_qpos'],float(ret[2])]

def guarded(f,what):
    def g(*a,**k):
        try:return f(*a,**k)
        except EnvFault:raise
        except Exception as ex:raise EnvFault(what+': '+repr(ex)[:400]) from ex
    return g

class Scene:
    """Reset one start. The first reset of a start stores the sampled state, all later ones load it."""
    def __init__(self,case):
        self.case=case;self.env=None
    def __enter__(self):
        case=self.case;job=dict(suite=case['suite'],variant=case['variant'],seed=case['seed'],task=case['task'],episode=case['episode'] or 0)
        self.scope=extended_libero() if case['suite']=='libero_90' else nullcontext()
        self.scope.__enter__()
        np.random.seed(job['seed']);random.seed(job['seed'])
        self.env=env=libero.make(**job);self.info={}
        t=clock()
        if case['init']=='official':self.obs=env.reset()
        else:
            cls=libero._benchmark(case['variant'],case['suite'])[1];restore=cls.set_init_state
            path=H/'inputs'/(case['start']+'-raw.npy')
            def use_generated(obj,ignored):
                x=obj.get_sim_state().copy();self.info['sampled']=sha(x.tobytes())
                if case.get('light'):
                    m=obj.sim.model._model
                    for host,names in ((m,('light_diffuse','light_ambient','light_specular')),(m.vis.headlight,('diffuse','ambient','specular'))):
                        for n in names:
                            a=getattr(host,n);a[:]=a*np.array([1.,.78,.55])
                if not path.exists():
                    with path.open('xb') as f:np.save(f,x,allow_pickle=False)
                y=np.load(path,allow_pickle=False);self.info['used']=sha(y.tobytes())
                return restore(obj,y)
            with patch.object(cls,'set_init_state',use_generated):self.obs=env.reset()
        self.reset_s=clock()-t
        n=self.n=env._env
        if env.max_steps!=case['limit'] or env.steps or n.check_success():raise EnvFault('bad reset')
        self.renderer=soft.renderer();self.state=n.get_sim_state().copy()
        self.sha=sha(self.state.tobytes());self.image=sensor.image(self.obs)
        return self
    def __exit__(self,*a):
        try:
            if self.env is not None:self.env.close()
        finally:self.scope.__exit__(None,None,None)

class Watch(score_only.Watch):
    def __init__(self,n):
        # libero_spatial_task/0 lists only the bowl. The *_task files name the basket region.
        o=[k.replace('_contain_region','') for k in n.obj_of_interest]
        if len(o)==1:o.append('plate_1')
        class View:obj_of_interest=o;sim=n.sim;env=n.env
        super().__init__(View)

def score_start(case):
    with Scene(case) as s:
        t=clock();kind,image,out,calls=rule.score(s.obs,case['start']);c=s.obs.camera
        with (H/'inputs'/(case['start']+'.npz')).open('xb') as f:np.savez_compressed(f,rgb=c.rgb,depth=c.depth,K=c.K,T=c.T,z=s.obs.table_z,state=s.state)
        return dict(start=case['start'],host=os.uname()[1],code=CODE,renderer=s.renderer,instruction=s.obs.instruction,kind=kind,state=s.sha,image=s.image,raster=image,
            initial=s.info,scores={k:dict(tier=v[0],key=v[1],detail=v[2]) for k,v in out.items()},
            model=[dict(choice=m['choice'],answer=m['answer'],seconds=m['seconds'],sha=m['sha']) for m in calls],reset_s=s.reset_s,score_s=clock()-t)

def execute(case,arm,tag,expect=None):
    """tag names this attempt (start or start plus r for the repeat). Success is read only after the controller stops."""
    with Scene(case) as s:
        if expect and (s.sha!=expect['state'] or s.image!=expect['image']):raise EnvFault('start differs from the scored start')
        env,obs,n=s.env,s.obs,s.n
        watch=Watch(n);acts=[];times=[];native=guarded(n.step,'simulator step')
        def logged(a):
            z=np.asarray(a).copy();ret=native(a)
            times.append(1000*(clock()-t0));acts.append(trace(z,ret));watch.tick();return ret
        eye=sensor.Sensor(arm,guarded(view.overhead,'renderer'));error=None
        with patch.object(n,'step',logged):
            t0=clock()
            try:rec=skill.execute(obs,env,arm,t0,[],eye,tag+'-'+arm)
            except EnvFault:raise
            except Exception as ex:
                error=repr(ex)[:300];rec=dict(moves=None,failure='controller error',chosen=None)
            t1=clock()
        arr=np.asarray(acts,dtype='<f8').reshape(-1,13);res=env.result()
        if not (env.steps==len(arr)<=case['limit'] and np.isfinite(arr).all() and np.abs(arr[:,:7]).max(initial=0)<=1.000001):raise EnvFault('bad trace')
        if arr[:-1,-1].any() or bool(len(arr) and arr[-1,-1])!=res['success']:raise EnvFault('success flag and trace disagree')
        hit=np.flatnonzero(np.linalg.norm(arr[:,7:10]-obs.arms['right'].xyz,axis=1)>=.001) if len(arr) else []
        log=eye.log[0] if eye.log else {};m=log.get('model')
        tail=[]
        if res['success']:
            for u in HOLD:
                a=np.asarray(u,dtype=float);ret=native(a.copy());tail.append(trace(a,ret));watch.tick()
        post=np.asarray(tail,dtype='<f8').reshape(-1,13)
        path=H/'out'/(tag+'-'+arm+'.npz');tmp=path.with_name(path.name+'.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,trace=arr,post=post,times=times,object_log=np.asarray(watch.rows))
        tmp.replace(path)
        for j,frame in enumerate(eye.frames):
            c=frame.camera
            with (H/'inputs'/f'{tag}-{arm}-top.npz').open('wb') as f:np.savez_compressed(f,rgb=c.rgb,depth=c.depth,K=c.K,T=c.T,z=frame.table_z)
        cached=bool(m and m['cache']);extra=m['seconds'] if cached else 0.
        return dict(start=case['start'],tag=tag,arm=arm,view=arm in TOP,host=os.uname()[1],cpu=os.cpu_count(),code=CODE,renderer=s.renderer,
            success=int(res['success']),sustained50=int(res['success'] and bool(post[:,-1].all())),steps=len(arr),
            inside_limit=int(len(arr)+50<=case['limit']),failure=rec['failure'],error=error,
            moves=rec['moves'],plan=log.get('selected'),model=m,model_calls=int(m is not None),model_cached=cached,
            first_motion_s=times[hit[0]]/1000 if len(hit) else None,policy_s=t1-t0+extra,reset_s=s.reset_s,
            initial=s.info,state=s.sha,image=s.image,branch_image=log.get('image'),
            command=sha(arr[:,:7].tobytes()),trajectory=sha(arr.tobytes()),archive=digest(path),started=time.time()-(clock()-t0))
