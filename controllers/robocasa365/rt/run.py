"""One reset, one live instruction, one attempt. main() follows runner.py of the sealed package step by step; the Host class (recording, cameras, clock)
is the one of the package itself, unchanged. Different here: where files go, no guard for a shared server, no idle-priority check, extra timing fields."""
import argparse,hashlib,json,os,platform,resource,sys,threading,time,traceback
START=time.perf_counter();T0=time.time()
from pathlib import Path
RT=Path(os.environ['RT']);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=argparse.ArgumentParser();[a.add_argument(k)for k in('package','task','seed','out')];a.add_argument('--split',default='target');a.add_argument('--public',action='store_true');a.add_argument('--lazy',action='store_true');a=a.parse_args()
PKG=Path(a.package).resolve();OUT=Path(a.out).resolve();job=dict(task=a.task,split=a.split,seed=int(a.seed));UID=hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()[:16]
def refuse(why):print('REFUSED',why,flush=True);sys.exit(3)
def put(name,x):
    q=OUT/('.'+name);q.write_text(json.dumps(x,allow_nan=False));os.replace(q,OUT/name)
def sealed():
    rows=[l.split('  ',1)for l in(PKG/'seal.sha256').read_text().splitlines()]
    for d,n in rows:
        if sha(PKG/n)!=d:refuse('package changed: '+n)
    return sha(PKG/'seal.sha256')
if PKG.parent!=Path(os.environ['CASA540_PROJECT']).resolve():refuse('package must be a folder directly inside '+os.environ['CASA540_PROJECT'])
public={q['uid']for q in json.loads((RT/'target250.json').read_bytes())}
if(UID in public)!=a.public:refuse('a public start needs --public, a development start must not have it')
SEAL=sealed();meta=json.loads((PKG/'meta.json').read_bytes());assert Path.cwd()==PKG
import route
R=route.Routes(Path(os.environ['TMPDIR'])/'mjcf');sys.meta_path.insert(0,R)
sys.path.insert(0,str(PKG))
import numpy as np
import runner
from runner import Host,clean
FLAT=os.environ.get('CASA_FLAT','1')=='1'
def flat():
    """The first server draws with Mesa 20.0, whose llvmpipe announces 4 samples but stores one (no edge smoothing). Mesa 25 really stores 4. Right after MuJoCo has
    made its offscreen buffers, give them one sample in the same formats. The resolve buffers and the read path of MuJoCo stay as they are."""
    import mujoco;make=mujoco.MjrContext
    def context(*x,**k):
        c=make(*x,**k)
        if c.offSamples:
            from OpenGL import GL as gl
            for b in(c.offColor,c.offDepthStencil):
                gl.glBindRenderbuffer(gl.GL_RENDERBUFFER,b);q=lambda n:int(gl.glGetRenderbufferParameteriv(gl.GL_RENDERBUFFER,n))
                f,w,h,n=q(gl.GL_RENDERBUFFER_INTERNAL_FORMAT),q(gl.GL_RENDERBUFFER_WIDTH),q(gl.GL_RENDERBUFFER_HEIGHT),q(gl.GL_RENDERBUFFER_SAMPLES)
                gl.glRenderbufferStorage(gl.GL_RENDERBUFFER,f,w,h);assert q(gl.GL_RENDERBUFFER_SAMPLES)==0;buffers.append([f,w,h,n])
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER,c.offFBO);assert gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)==gl.GL_FRAMEBUFFER_COMPLETE and gl.glGetError()==0
        return c
    mujoco.MjrContext=context
buffers=[]
spent=dict(render=0.,draws=0,step=0.,steps=0,late=0);peak=dict(tree_rss_gb=0.)
def memory():
    """Largest resident memory of this process and its children together (shared pages counted once per process)."""
    me=os.getpid();page=os.sysconf('SC_PAGE_SIZE')
    while True:
        par={}
        for p in os.listdir('/proc'):
            if p.isdigit():
                try:f=open('/proc/%s/stat'%p).read().rsplit(') ',1)[1].split();par[int(p)]=(int(f[1]),int(f[21])*page)
                except(OSError,IndexError):pass
        tot=0;grow={me}
        while grow:
            tot+=sum(par[p][1]for p in grow if p in par);grow={k for k,(q,_)in par.items()if q in grow}
        peak['tree_rss_gb']=max(peak['tree_rss_gb'],round(tot/2**30,2));time.sleep(2)
def now():return round(int(open('/proc/self/statm').read().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**30,2)
def timed(obj,name,key,count=None):
    f=getattr(obj,name)
    def g(*x,**k):
        t=time.perf_counter()
        try:return f(*x,**k)
        finally:
            spent[key]+=time.perf_counter()-t
            if count:spent[count]+=1
    setattr(obj,name,g)
class Lazy(dict):
    """Observation of one step whose pictures are drawn when somebody reads them. The state cannot change before the next step, so the picture is the same one
    the step would have drawn. A picture nobody reads is not drawn. A copy of this dict has no picture keys, so nothing can receive an empty picture."""
    def __missing__(self,k):
        name=k[6:]if k.startswith('video.')else''
        for t in('_image','_depth'):
            if name.endswith(t):name=name[:-6];break
        if name not in CAMERAS:raise KeyError(k)
        assert self.sim.data.time==self.at,'picture of an earlier step';depth=name==CAMERAS[0]
        x=self.sim.render(camera_name=name,width=256,height=256,depth=depth);rgb=np.copy((x[0]if depth else x)[::-1]);self['video.'+name]=rgb;spent['late']+=1
        if depth:self['video.'+name+'_image']=rgb;self['video.'+name+'_depth']=np.copy(np.expand_dims(x[1],-1)[::-1]).astype(np.float32)
        return self[k]
CAMERAS=('robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand')
def lazy(env):
    """Called after the reset. The three pictures of the reset are drawn as always and must equal the late ones."""
    from robosuite.utils.binding_utils import MjSim
    sim=env.native.sim;draw=MjSim.render;off=[False];none=np.zeros((256,256,3),np.uint8);far=np.zeros((256,256),np.float32)
    def render(self,*x,**k):
        if not off[0]:return draw(self,*x,**k)
        assert not x and k['width']==k['height']==256 and k['camera_name']in CAMERAS;return(none,far)if k['depth']else none
    MjSim.render=render;step=env.gym.step
    def late(raw):
        z=Lazy({k:v for k,v in raw.items()if not k.startswith('video.')});z.sim=sim;z.at=sim.data.time;return z
    def g(cmd):
        off[0]=True
        try:out=step(cmd)
        finally:off[0]=False
        return(late(out[0]),*out[1:])
    env.gym.step=g;z=late(env.raw);pics=[k for k in env.raw if k.startswith('video.')];assert len(pics)==5
    for k in pics:assert np.array_equal(z[k],env.raw[k])and z[k].dtype==env.raw[k].dtype and z[k].shape==env.raw[k].shape,k
def main():
    import program
    program.verify();import cams,eyes
    try:                                              # the archived planner names the folder of the first server
        import common194;common194.HOST_ROOT=Path(os.environ['CASA540_PROJECT']);common194.WEIGHTS=common194.HOST_ROOT.parent/'robotwin_20261216/checkpoints'/common194.MODEL
    except ImportError:pass
    from scripts.audit_rim import software_renderer
    software_renderer()
    from airdive_casa import adapter
    import robocasa,mujoco,guardcam
    assert robocasa.__version__=='1.0.1'and mujoco.__version__=='3.3.1'
    if FLAT:flat()
    from robosuite.utils.binding_utils import MjSim
    timed(MjSim,'render','render','draws')
    threading.Thread(target=memory,daemon=True).start();imports_s=time.perf_counter()-START
    with(OUT/'start.json').open('x')as f:json.dump(dict(timestamp=time.time(),uid=UID,job=job,tag=meta['tag'],host=platform.node(),core=sorted(os.sched_getaffinity(0))),f)
    guardcam.bind();t=time.perf_counter();env=adapter.make(**job);make_s=time.perf_counter()-t;rss=[now()]
    try:
        t=time.perf_counter();obs=env.reset();reset_s=time.perf_counter()-t;rss.append(now())
        from OpenGL import GL
        env.native.sim._render_context_offscreen.gl_ctx.make_current();renderer=GL.glGetString(GL.GL_RENDERER).decode()
        assert'llvmpipe'in renderer and env.steps==0
        record=dict(index=0,uid=UID,job=job,tag=meta['tag'],program=meta['program'],renderer=renderer,core=sorted(os.sched_getaffinity(0)),
            budget=env.max_steps,instruction=obs.instruction,setup_s=env.start-START,control_start=time.time(),trace=[],audit=[],
            first_command_ms=None,first_motion_ms=None,first_motion_step=None,views=1,cameras=[],route=None,outcome=None,controller_error=None)
        before=dict(spent)
        if a.lazy:lazy(env)
        timed(env.gym,'step','step','steps')          # below the recording point of Host, so its own bookkeeping is not in here
        host=Host(env,obs,record,guardcam,cams,str(OUT/'ep'));eyes.install(env,record)
        record['checks']=[guardcam.check(env,'initial')];record['route']=program.plan(obs.instruction)
        if record['route']:record['part']=next(dict(name=e['name'],folder=e['folder'],pin=e['pin'])for e in program.MANIFEST['parts']if e['name']==record['route'][1])
        print('initial',record['route'],repr(obs.instruction),record['checks'][0]['valid'],flush=True)
        if record['route']is None:record['outcome']=dict(issued=False,reason='no skill for this instruction')
        elif not record['checks'][0]['valid']:record['camera_invalid']='initial';record['outcome']=dict(issued=False,reason='initial camera rejection')
        else:
            try:record['outcome']=program.run(host)
            except Exception as e:record['controller_error']=repr(e)[:500];record['outcome']=dict(reason='controller exception',traceback=traceback.format_exc()[-4000:])
        assert env.steps==len(record['trace'])and env.success==(bool(record['trace'])and record['trace'][-1]['success'])
        record.update(steps=env.steps,success=any(x['success']for x in record['trace']),elapsed_s=time.perf_counter()-env.start,
            fields={k:runner.sha(v)for k,v in host.data.items()},contacts=list(host.contacts.values()))
        for tag,frame in host.frames.items():         # the first frame is kept for refused starts too
            with open(OUT/f'ep.{tag}.npz','xb')as f:np.savez_compressed(f,**frame)
        put('ep.result.json',clean(record))
        judged=[x[-1]for x in record.get('judge')or[]];d={k:round(spent[k]-before[k],3)for k in spent}
        timing=dict(imports_s=imports_s,make_s=make_s,reset_s=reset_s,setup_s=record['setup_s'],control_s=record['elapsed_s'],render_in_setup_s=before['render'],render_s=d['render'],draws=d['draws'],
            step_s=d['step'],steps=env.steps,judge_calls=len(judged),judge_wait_s=sum(judged))
    finally:env.close()
    rt=R.done();put('ep.route.json',rt);sealed_after=sealed();assert sealed_after==SEAL
    ru=[resource.getrusage(w)for w in(resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    timing=dict({k:round(v,3)for k,v in timing.items()},wall_s=round(time.perf_counter()-START,3),cpu_s=round(sum(u.ru_utime+u.ru_stime for u in ru),1),max_rss_gb=[round(u.ru_maxrss/2**20,2)for u in ru],rss_after_make_and_reset_gb=rss,**peak)
    files={p.name:sha(p)for p in sorted(OUT.iterdir())if p.name not in('log','receipt.json')and not p.name.startswith('.')}
    put('receipt.json',clean(dict(uid=UID,job=job,public=a.public,tag=meta['tag'],program=meta['program'],seal=SEAL,route=record['route'],instruction=record['instruction'],success=record['success'],steps=record['steps'],
        budget=record['budget'],first_motion_ms=record['first_motion_ms'],controller_error=record['controller_error'],camera_invalid=record.get('camera_invalid'),refused_cameras=len(record['eyes']['refused']),views=record['views'],
        host=platform.node(),cpus=sorted(os.sched_getaffinity(0)),renderer=renderer,one_sample=FLAT,lazy=a.lazy,late_pictures=spent['late'],judge_server=os.environ.get('JUDGE_SOCK','')!='',buffers=buffers[-2:],vector_width=os.environ['LP_NATIVE_VECTOR_WIDTH'],gallivm=os.environ.get('GALLIVM_PERF'),lp_threads=os.environ['LP_NUM_THREADS'],runtime={n:sha(RT/n)for n in('boot.sh','py.sh','episode.sh','route.py','run.py','site/sitecustomize.py')},
        t0=T0,t1=time.time(),timing=timing,files=files)))
    print('RESULT',UID,record['route'],env.steps,record['success'],record['controller_error'],json.dumps(timing),flush=True)
main()
