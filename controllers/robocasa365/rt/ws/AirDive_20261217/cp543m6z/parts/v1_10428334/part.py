"""Version 1 (sealed package cp543panel1) without its kettle: suite7 with pilot7, the version 407 drawer handler and the mug and board skills.
Interface 'host': the drawer and mug skills need the environment handle, as in version 1. Pictures are limited to the robot's own three cameras by the host (eyes.py).
Changed against version 1: the kettle handler with its two virtual cameras is gone from this file and from doors/combined/suite7/worker.py. Nothing else."""
import hashlib,importlib,importlib.util,os,re,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
K=HERE.parents[2]
STACK=K/'lean543ux'                 # read-only, every file is checked against fixed543/reference.json
SKILL='64d11eb07e8ee8fbc980d7675431b383407d5126e23b4dc1295165ee1ade7f1e'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _suite():
    f=HERE/'doors/combined/suite7/worker.py'
    spec=importlib.util.spec_from_file_location('suite7_worker',f)
    m=importlib.util.module_from_spec(spec);sys.modules['suite7_worker']=m;spec.loader.exec_module(m)
    return m
suite=_suite()
def accepts(text):return suite.select(text)
class Port:
    """send(cmd,stage) plus the verified Cartesian converter that only the board skill asks for."""
    def __init__(self,env,send):self.env,self.send,self.native=env,send,None
    def __call__(self,cmd,stage):return self.send(cmd,stage)
    def target(self,*a):
        if self.native is None:self.native=sys.modules['fixed543.entry'].NativePort(self.env,self.send)
        return self.native.target(*a)

class Planner:
    """Frozen Qwen2.5-VL-3B, FP32 on this episode's single core. Same decode code as version 1; the first server needs its glibc wrapper."""
    def __init__(self):
        from common194 import WEIGHTS
        from airdive.qwen import FrozenQwen
        if not sys.modules['program'].weights_meta(WEIGHTS):raise RuntimeError('model files changed')
        q=self.q=FrozenQwen.__new__(FrozenQwen)
        q.size=448
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        R=K.parent/'robotwin_20261216';python=[str(R/'rt_py.sh'),str(R/'env_lb')]if os.environ.get('RT_ENV')else[str(R/'env_lb/bin/python')];t=time.perf_counter()
        q.proc=subprocess.Popen([*python,'-Bu',str(HERE/'planner/worker1.py'),str(WEIGHTS)],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        try:
            q.info=dict(q._read(),threads=1)
            if not q.info.get('ready') or q.info.get('device')!='cpu':raise RuntimeError('planner %s'%q.info)
        except BaseException:
            q.close();raise
        q.info['load_s']=time.perf_counter()-t
        self.calls=0
    def predict(self,*a,**k):
        self.calls+=1
        return self.q.predict(*a,**k)
    def close(self):self.q.close()

def drawer395(env,obs,model):
    if sha(STACK/'skill395.py')!=SKILL:raise RuntimeError('skill395 changed')
    sys.path.insert(0,str(STACK))
    k=importlib.import_module('skill395')   # its own import checks pin the whole 407 stack
    if Path(k.__file__).resolve()!=(STACK/'skill395.py').resolve():raise RuntimeError('wrong skill395')
    if k.route(obs.instruction)!='primary_drawer':return dict(issued=False,reason='skill395 did not accept the sentence')
    return k.rollout(env,obs,model,'stream',1)

# casa_v8/atomic: a skill that stops by its own checks with steps left is asked again from a place a few centimetres beside the first one.
AGAIN=('faucet','rack','microwave','mixer')
SIDE=((0.,.08),(0.,-.08),(-.07,0.),(-.07,.08),(-.07,-.08))      # metres from the first place, x forward, y left
def again(host,label):
    import numpy as np
    d=str(HERE/'again');sys.path.insert(0,d)
    try:
        import hand,arm,see
    finally:sys.path.remove(d)
    env,obs=host.env,host.obs;v0={k:np.array(host.data[k],copy=True)for k in('hand','opening','base','quat','arm','rot')};v0['opening']=float(v0['opening'])
    log=[];h=hand.Hand(v0,host.send,10**6,log);p0,R0=h.pose();b0=v0['base'][:2].copy();M=see.yawmat(v0['quat'])[:2,:2];tries=[]
    def send(cmd,stage):
        done,s=host.send(cmd,stage);h.s={k:s[k]for k in h.s};h.q=arm.solve(h.q,*h.pose(rel=True),n=5)[0];h.mark();return done,s
    def grab(name,k):
        if k==0:return host.grab(name)
        tag='%s_again%d'%(name,k)
        if name in('wrist','right','right_after'):
            import wrist
            assert tag not in host.frames
            v=wrist.read(env,'robot0_eye_in_hand'if name=='wrist'else'robot0_agentview_right');host.frames[tag]=v;host.record['views']+=1;return v
        return host.grab(tag)
    out=None
    for k in range(len(SIDE)+1):
        if k==0:
            frame=dict(host.data);frame.pop('table_z')
        else:
            off=SIDE[k-1]
            try:
                h.grip(False,8,'open');moved=(h.s['base'][:2]-b0)@M
                if np.linalg.norm(moved)<.15:h.home()
                h.drive(np.asarray(off)-(h.s['base'][:2]-b0)@M,'other place')
                h.follow(p0,R0,'start posture',tol=.010,rot=.05,slack=20);h.settle(p0,R0,'start posture')
            except hand.Done:break
            if env.terminal or env.max_steps-env.steps<60:break
            frame=dict(host.grab('left_again%d'%k))
        r=suite.Worker().run(obs.instruction,env.max_steps,simulator=True,checked=True,frame=frame,send=Port(env,send),grab=lambda n:grab(n,k));c=r.get('controller_output')or{}
        tries.append(dict(k=k,reason=c.get('reason')or r.get('reason'),steps=env.steps));out=r
        if env.terminal:break
    c=(out or{}).get('controller_output')
    return dict(out or{},reason=(c or{}).get('reason'),tries=tries,moves=log)
def run(host):
    obs,env=host.obs,host.env;label=accepts(obs.instruction)
    old_drawer=label=='drawer' and re.fullmatch(r'open the (left|right) drawer',' '.join(obs.instruction.lower().strip(' .').split()))
    host.record['v1_handler']='skill395'if old_drawer else'suite7'
    model=None
    try:
        if old_drawer or label=='mug':
            model=Planner();host.record['planner']=dict(model.q.info)
        if old_drawer:return drawer395(env,obs,model)
        if label=='mug':
            w=suite.Worker(mug_stack_path=STACK)
            return w.run(obs.instruction,env.max_steps,simulator=True,checked=True,mug_environment=env,mug_observation=obs,mug_planner=model)
        if label in AGAIN:return again(host,label)
        w=suite.Worker();frame=dict(host.data)
        if label not in ('shelf','board'):frame.pop('table_z')
        return w.run(obs.instruction,env.max_steps,simulator=True,checked=True,frame=frame,send=Port(env,host.send),grab=host.grab)
    finally:
        if model is not None:
            host.record['planner']['calls']=model.calls;model.close()
