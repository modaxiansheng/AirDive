"""One reset, one live instruction, one attempt. The controller sees text, RGB-D, calibration and proprioception only."""
import hashlib,json,math,os,sys,time,traceback
from pathlib import Path
START=time.perf_counter()
D=Path.cwd();sys.path.insert(0,str(D))
import numpy as np
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v)for k,v in x.items()}
    if isinstance(x,(list,tuple,set)):return [clean(v)for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):return repr(x)
    if x is None or isinstance(x,(str,int,float,bool)):return x
    return repr(x)[:300]
def write(path,data):
    with Path(path).open('x')as f:json.dump(clean(data),f,allow_nan=False)
WATCH=('door','hinge','fridge','mixer','kettle','stand','handle','lever','button','sink','spout','knob','burner','rack','dishwasher','blender','lid','drawer')

class Host:
    def __init__(self,env,obs,record,guard,cams,out):
        self.env,self.obs,self.record,self.guard,self.cams,self.out=env,obs,record,guard,cams,out
        self.data=self.arrays(obs);self.frames={'start':self.data};self.contacts={}
        sim=env.native.sim
        self.joints=[(n,int(sim.model.jnt_qposadr[j]),float(sim.data.qpos[int(sim.model.jnt_qposadr[j])]))
                     for j in range(int(sim.model.njnt)) for n in [sim.model.joint_id2name(j) or ''] if any(w in n.lower()for w in WATCH)]
        self.native_step=env.gym.step;env.gym.step=self.step      # the single recording point for every skill
    def proprio(self,raw=None):
        d=self.env.raw if raw is None else raw;p=self.env.proprio()['right']
        opening=p.opening
        if raw is not None:
            q=raw['state.gripper_qpos'];opening=float(np.clip(abs(q[0]-q[1])/.08,0.,1.))
        a=lambda k:np.asarray(d[k]).copy()
        return dict(hand=p.xyz.copy(),opening=opening,base=a('state.base_position'),quat=a('state.base_rotation'),
                    arm=a('state.end_effector_position_relative'),rot=a('state.end_effector_rotation_relative'))
    def arrays(self,obs):
        v=obs.camera
        return dict(table_z=obs.table_z,rgb=v.rgb.copy(),depth=v.depth.copy(),K=v.K.copy(),T=v.T.copy(),**self.proprio())
    def step(self,cmd):
        """Record and pass through. Joint, contact and success values stay in the record, the controller never gets them."""
        r,env=self.record,self.env
        ts=(time.perf_counter()-env.start)*1000
        if r['first_command_ms']is None and any(np.any(np.abs(v)>1e-7)for k,v in cmd.items()if k not in('action.gripper_close','action.control_mode')):
            r['first_command_ms']=ts;self.before=self.env.proprio()['right'].xyz.copy()
        out=self.native_step(cmd)
        end=(time.perf_counter()-env.start)*1000;state=self.proprio(out[0]);n=len(r['trace'])+1
        if r['first_motion_ms']is None and r['first_command_ms']is not None and np.linalg.norm(state['hand']-self.before)>=.001:
            r['first_motion_ms']=end;r['first_motion_step']=n
        r['trace'].append(dict(t=n,cmd={k:np.asarray(v).copy()for k,v in cmd.items()},stage=self.stage,state=state,start_ms=ts,end_ms=end,
                               success=bool(out[4]['success']),done=bool(out[2]),truncated=bool(out[3])))
        if n==1:print('command',self.stage,round(ts),flush=True)
        sim=env.native.sim;touched=set()
        for j in range(int(sim.data.ncon)):
            c=sim.data.contact[j]
            pair=tuple(sorted(sim.model.body_id2name(int(sim.model.geom_bodyid[g]))or'' for g in(c.geom1,c.geom2)))
            if any(x in''.join(pair).lower()for x in('finger','robot0','gripper')):touched.add(pair)
        for pair in touched:
            q=self.contacts.setdefault(pair,[pair,n,n,0]);q[2]=n;q[3]+=1
        r['audit'].append([n,{name:float(sim.data.qpos[k])-v for name,k,v in self.joints if abs(sim.data.qpos[k]-v)>1e-4}])
        return out
    stage=None;limit=100
    def send(self,cmd,stage):
        env=self.env
        assert not env.terminal and env.steps<env.max_steps
        assert all(np.isfinite(a).all()and np.abs(a).max()<=1.00000001 for a in cmd.values())
        if env.last is not None:
            wait=env.last+.05-time.perf_counter()
            if wait>0:time.sleep(wait)
        env.last=time.perf_counter();env.timestamps.append(env.last);self.stage=stage
        env.raw,_,done,trunc,info=env.gym.step(cmd)
        env.steps+=1;env.success=bool(info['success'])
        env.terminal=bool(env.success or done or trunc or env.steps>=env.max_steps)
        return env.terminal,self.proprio()
    def grab(self,name):
        """Native cameras only. 'wrist' and 'right' are RGB with calibration, everything else is the left RGB-D view."""
        r=self.record
        assert name.isidentifier() and name not in self.frames
        if name=='wrist' or name in('right','right_after'):
            import wrist
            v=wrist.read(self.env,'robot0_eye_in_hand' if name=='wrist' else 'robot0_agentview_right')
        else:
            v=self.arrays(self.env.observe())
            if r['route'][0]not in('shelf','board'):v.pop('table_z')
            check=self.guard.check(self.env,name);r['checks'].append(check)
            if not(check['valid']and check['same_rgb']and check['same_depth']):
                r['camera_invalid']=name
                if r['route'][0]=='board':return None
                raise RuntimeError('camera readback '+name)
        self.frames[name]=v;r['views']+=1
        return v
    def view(self,camera):
        """One of the robot's own cameras as calibrated RGB-D plus proprioception. Rendering must not advance the simulation."""
        return dict(self.cams.read(self.env,camera),**self.proprio())
    def first(self):
        """The left view again through the three-camera reader, compared with the picture the reset returned."""
        v=self.view('left');c=self.obs.camera
        self.record['left_same_as_reset']=bool(np.array_equal(v['rgb'],c.rgb)and np.allclose(v['depth'],c.depth,equal_nan=True)and np.allclose(v['K'],c.K)and np.allclose(v['T'],c.T))
        if not self.record['left_same_as_reset']:raise RuntimeError('left camera differs from the reset picture')
        return v
    def grab_rgbd(self,name,camera='left'):
        """For the skills that name their camera: 'left', 'right' or 'wrist', always with depth. Anything else raises, no other view is given."""
        r=self.record
        if camera not in('left','right','wrist'):raise ValueError('no such camera '+repr(camera))
        assert name.isidentifier() and name not in self.frames and r['views']<self.limit
        v=self.view(camera);self.frames[name]=v;r['views']+=1;r['cameras'].append([name,camera,self.env.steps])
        return v

def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.nice(0)==19 and os.sched_getscheduler(0)==os.SCHED_IDLE
    meta=json.loads((D/'meta.json').read_bytes());i=int(sys.argv[1]);out=D/f't{i}'
    q=json.loads((D/'plan.json').read_bytes())[i];job=q['job']
    assert len(os.sched_getaffinity(0))==1 and os.sched_getaffinity(0)<=set(meta['cpus'])
    assert hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()[:16]==q['uid']
    import program                                   # imports and hash checks fail before the start is opened
    program.verify();import cams,eyes
    from scripts.audit_rim import software_renderer
    software_renderer()
    from airdive_casa import adapter
    import robocasa,mujoco,guardcam
    assert robocasa.__version__=='1.0.1' and mujoco.__version__=='3.3.1'
    write(str(out)+'.start',dict(timestamp=time.time(),uid=q['uid'],job=job,tag=meta['tag'],core=sorted(os.sched_getaffinity(0))))
    guardcam.bind()
    env=adapter.make(**job)
    try:
        obs=env.reset()
        from OpenGL import GL
        env.native.sim._render_context_offscreen.gl_ctx.make_current()
        renderer=GL.glGetString(GL.GL_RENDERER).decode()
        assert 'llvmpipe'in renderer and env.steps==0
        record=dict(index=i,uid=q['uid'],job=job,tag=meta['tag'],program=meta['program'],renderer=renderer,core=sorted(os.sched_getaffinity(0)),
            budget=env.max_steps,instruction=obs.instruction,setup_s=env.start-START,control_start=time.time(),trace=[],audit=[],
            first_command_ms=None,first_motion_ms=None,first_motion_step=None,views=1,cameras=[],route=None,outcome=None,controller_error=None)
        host=Host(env,obs,record,guardcam,cams,str(out));eyes.install(env,record)
        record['checks']=[guardcam.check(env,'initial')]
        record['route']=program.plan(obs.instruction)
        if record['route']:record['part']=next(dict(name=e['name'],folder=e['folder'],pin=e['pin'])for e in program.MANIFEST['parts']if e['name']==record['route'][1])
        print('initial',i,record['route'],repr(obs.instruction),record['checks'][0]['valid'],flush=True)
        if record['route']is None:record['outcome']=dict(issued=False,reason='no skill for this instruction')
        elif not record['checks'][0]['valid']:
            record['camera_invalid']='initial';record['outcome']=dict(issued=False,reason='initial camera rejection')
        else:
            try:record['outcome']=program.run(host)
            except Exception as e:             # a crash of the controller is a loss of this start, never a rerun
                record['controller_error']=repr(e)[:500];record['outcome']=dict(reason='controller exception',traceback=traceback.format_exc()[-4000:])
        assert env.steps==len(record['trace']) and env.success==(bool(record['trace'])and record['trace'][-1]['success'])
        record.update(steps=env.steps,success=any(x['success']for x in record['trace']),elapsed_s=time.perf_counter()-env.start,
            fields={k:sha(v)for k,v in host.data.items()},contacts=list(host.contacts.values()))
        if record['route']is not None:
            for tag,frame in host.frames.items():
                with open(f'{out}.{tag}.npz','xb')as f:np.savez_compressed(f,**frame)
        write(str(out)+'.result.json',record)
        print('RESULT',i,q['uid'],record['route'],env.steps,record['success'],str(record['controller_error']),flush=True)
    finally:env.close()
if __name__=='__main__':main()
