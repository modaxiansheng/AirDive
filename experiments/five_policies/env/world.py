"""One LIBERO-Plus episode: World(suite, official variant name, env_seed, limit). Needs env.sh (LIBERO-Plus and base LIBERO share one import name).
    w=World('libero_spatial','pick_up_..._add_28',1743,330)     # official init state 0, ten settling steps, gripper open (not counted)
    w.instruction; w.obs(); w.step(action,'delta'|'absolute'); w.success; w.success_step; w.steps; w.state_hash; w.scene_hash; w.image_hash; w.close()
Order of the three seeds and calls follows the public evaluations: seed, build, seed, reset, set_init_state, settle."""
import contextlib,ctypes,hashlib,io,os,random,re
from pathlib import Path
SETTLE=10                                  # openvla/openpi num_steps_wait=10 and LeRobot num_steps_wait=10, action [0,0,0,0,0,0,-1]
IMAGE=256
def _egl_of_card(card):
    """EGL counts its devices in another order than CUDA. The driver tells which EGL device belongs to the card (EGL_CUDA_DEVICE_NV).
    'mesa': the software device, for checks on the processor."""
    from mujoco.egl import egl_ext as EGL
    from OpenGL import EGL as G
    f=ctypes.cast(int(G.eglGetProcAddress('eglQueryDeviceAttribEXT')),ctypes.CFUNCTYPE(ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_ssize_t)))
    from OpenGL.EGL.EXT.device_base import eglQueryDeviceStringEXT
    for i,d in enumerate(EGL.eglQueryDevicesEXT()):
        ext=(eglQueryDeviceStringEXT(d,0x3055) or b'').decode()
        if card=='mesa':
            if 'EGL_MESA_device_software' in ext:return i
            continue
        if 'EGL_NV_device_cuda' not in ext:continue
        v=ctypes.c_ssize_t(-1)
        if f(ctypes.cast(d,ctypes.c_void_p),0x323A,ctypes.byref(v))==1 and v.value==int(card):return i
    raise RuntimeError(f'no EGL device for card {card}')
if os.environ.get('SIM_CARD') is not None:os.environ['MUJOCO_EGL_DEVICE_ID']=str(_egl_of_card(os.environ['SIM_CARD']))
import numpy as np,torch
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import libero.libero.envs.bddl_utils as BDDL
sha=lambda b:hashlib.sha256(b).hexdigest()
OPEN=np.array([0.,0.,0.,0.,0.,0.,-1.])
SUFFIX=re.compile(r'(_view_0_0_100_0_0_initstate_[1-9]\d*|_add_\d+|_level\d+_sample\d+)$')      # our two categories only

def files(suite,name):
    """(argument for the env, BDDL file, init file, original task). Same rule as Benchmark.get_task_init_states of LIBERO-Plus; test.py compares."""
    base=SUFFIX.sub('',name);b,i=(Path(get_libero_path(k)) for k in ('bddl_files','init_states'))
    if '_view_' in name:real,init=b/suite/f'{base}.bddl',i/suite/f'{base}.pruned_init'
    elif name!=base:real,init=b/suite/f'{name}.bddl',i/'libero_newobj'/suite/f'{name}.pruned_init'
    else:real,init=b/suite/f'{base}.bddl',i/suite/f'{base}.pruned_init'                          # the unperturbed task, for measuring only
    assert real.is_file() and init.is_file(),name
    return str(b/suite/f'{name}.bddl'),real,init,base
def init_state(init):
    from numpy.core.multiarray import _reconstruct
    with torch.serialization.safe_globals([_reconstruct,np.ndarray,np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))]):s=torch.load(init,map_location='cpu',weights_only=True)
    s=np.asarray(s);return s if s.ndim==2 else s.reshape(1,-1)
def command(suite,name):
    """The command of the original task (words of the file name, as every policy was trained), after a check that the variant's BDDL text is the one of the original task."""
    _,real,_,base=files(suite,name);text=lambda f:' '.join(BDDL.get_problem_info(str(f))['language_instruction'].split())
    a,b=text(real),text(real.parent.parent/suite/f'{base}.bddl');assert a==b,(name,a,b)
    return base.replace('_',' '),a

class World:
    def __init__(self,suite,name,env_seed,limit=10**9,settle=SETTLE):
        self.suite,self.name,self.limit=suite,name,limit;self.instruction,self.bddl_text=command(suite,name);arg,_,init,base=files(suite,name)
        np.random.seed(env_seed);random.seed(env_seed)            # LIBERO draws the place of the furniture while the scene is built and at reset
        with contextlib.redirect_stdout(io.StringIO()):
            self.env=OffScreenRenderEnv(bddl_file_name=arg,camera_names=['agentview','robot0_eye_in_hand'],camera_heights=IMAGE,camera_widths=IMAGE,control_freq=20)
            self.env.seed(env_seed);self.env.reset()
        assert self.env.noise==0;self.raw=self.env.set_init_state(init_state(init)[0])
        self.steps=0;self.success=False;self.success_step=None;self.trace=[]
        for _ in range(settle):self.raw,_,done,_=self.env.step(OPEN);assert not done,'solved before the first command'
        m=self.env.sim.model;fixed=[i for i in range(m.nbody) if m.body_dofnum[i]==0 and i and m.body_parentid[i]==0]
        self.scene={m.body_id2name(i):[round(float(x),6) for x in (*m.body_pos[i],*m.body_quat[i])] for i in fixed if m.body_id2name(i)}
        self.scene_hash=sha(repr(sorted(self.scene.items())).encode());self.state_hash=sha(self.env.get_sim_state().tobytes())
        o=self.obs();self.image_hash=sha(o['agentview'].tobytes()+o['wrist'].tobytes());self.home_joints=self.joints()
        from OpenGL import GL;self.renderer=(GL.glGetString(GL.GL_RENDERER) or b'').decode()
    def obs(self):
        """Pictures exactly as robosuite returns them (upside down against the usual view)."""
        r=self.raw;return dict(agentview=r['agentview_image'],wrist=r['robot0_eye_in_hand_image'],eef_pos=r['robot0_eef_pos'].copy(),eef_quat=r['robot0_eef_quat'].copy(),gripper_qpos=r['robot0_gripper_qpos'].copy())
    def step(self,action,mode='delta'):
        """The one door for every counted command. absolute: x,y,z (world, m), rotation vector (world) of the OSC reference frame (the grip site), gripper."""
        assert not self.success and self.steps<self.limit and mode in ('delta','absolute');a=np.asarray(action,dtype=float);assert a.shape==(7,) and np.isfinite(a).all()
        self.env.robots[0].controller.use_delta=mode=='delta';self.raw,_,done,_=self.env.step(a);self.steps+=1
        self.success=bool(done)
        if self.success:self.success_step=self.steps
        self.trace.append(np.r_[a,mode=='absolute',self.raw['robot0_eef_pos'],self.raw['robot0_eef_quat'],self.raw['robot0_gripper_qpos'],self.success])     # 7+1+3+4+2+1 = 18 columns
        return self.obs()
    @property
    def done(self):return self.success or self.steps>=self.limit
    def pose(self):
        """Position and orientation matrix of the OSC reference frame. The position equals robot0_eef_pos; robot0_eef_quat is the flange body, turned by a fixed angle."""
        r=self.env.robots[0];return self.env.sim.data.site_xpos[r.eef_site_id].copy(),self.env.sim.data.site_xmat[r.eef_site_id].reshape(3,3).copy()
    def joints(self):return self.env.sim.data.qpos[self.env.robots[0]._ref_joint_pos_indexes].copy()
    def opening(self):
        q=self.raw['robot0_gripper_qpos'];return float(np.clip(abs(q[0]-q[1])/.08,0,1))
    def truth(self):
        """Name and place of the requested object. Only for the record, never for a policy or a corrective step."""
        n=self.env.obj_of_interest[0];return n,self.env.sim.data.body_xpos[self.env.env.obj_body_id[n]].copy()
    def close(self):self.env.close()
