"""python vla.py --policy OpenVLA-OFT|Pi0.5 --variant pro|base --list L.csv --data DIR [--device cuda|cpu] [--max N]
Episodes of one VLA with the evaluation interface of its checkpoint. One process, one simulator, LIBERO_TYPE per process."""
import argparse,hashlib,json,os,random,sys,time,traceback
from pathlib import Path
ap=argparse.ArgumentParser()
for k in ('policy','variant','list','data'):ap.add_argument('--'+k,required=True)
ap.add_argument('--device',default='cuda');ap.add_argument('--max',type=int,default=10**9);ap.add_argument('--check',action='store_true');ap.add_argument('--card',type=int,default=0);ap.add_argument('--stop',default='')
A=ap.parse_args();sys.argv=sys.argv[:1]
os.environ['LIBERO_TYPE']='pro' if A.variant=='pro' else 'standard'
sys.path.insert(0,os.environ['RPENT_ROOT'])
import common
from robots.libero.env_server import build_env_cfg          # must be imported before anything that loads mujoco
if A.device=='cuda':
    from rpent.utils.egl import configure_egl_device
    os.environ.pop('MUJOCO_EGL_DEVICE_ID',None);configure_egl_device(A.card)
    assert os.environ.get('MUJOCO_EGL_DEVICE_ID') is not None,'no NVIDIA renderer'
import numpy as np,torch
from omegaconf import OmegaConf
from rlinf.envs.libero import libero_env
from rlinf.envs.libero.utils import get_benchmark_overridden
sha=lambda b:hashlib.sha256(b).hexdigest()
V=common.RUN.parent;torch.set_grad_enabled(False)
if A.device=='cuda':torch.cuda.set_device(A.card)

class Local:
    """RLinf's one-worker vector environment without the extra process, so that the look can use the same simulator."""
    def __init__(self,fns):
        assert len(fns)==1;self.env=fns[0]()
    def seed(self,s):return self.env.seed(s)
    def reset(self,id=None):return [self.env.reset()]
    def set_init_state(self,init_state,id=None):return [self.env.set_init_state(init_state[0])]
    def step(self,a,id=None):
        o,r,d,i=self.env.step(a[0]);return [o],np.array([r]),np.array([d]),[i]
    def close(self):self.env.close()
OFFICIAL=libero_env.LiberoEnv._init_env
def local(self):self.env=Local(self.get_env_fns())

def make_env(r):
    """Same construction as RPent's make_env (used for the 8,000 recorded Pi0.5 episodes)."""
    suite=get_benchmark_overridden(r['suite'])();n=[len(suite.get_task_init_states(t)) for t in range(r['task']+1)];assert n[-1]==50
    cfg=build_env_cfg(task_suite_name=r['suite'],specific_reset_id=sum(n[:-1])+r['start'],seed=r['env_seed'],max_episode_steps=10000)
    if A.policy=='OpenVLA-OFT':
        cfg.reset_gripper_open=False          # RLinf libero_130_grpo_openvlaoft.yaml, env.eval
        cfg.init_params.camera_depths=False   # RLinf env/libero_130.yaml has no depth
    return libero_env.LiberoEnv(cfg=cfg,num_envs=1,seed_offset=0,total_num_processes=1,worker_info=None)

class OFT:
    """RLinf model/openvla_oft.yaml with the overrides of libero_130_grpo_openvlaoft.yaml."""
    chunk=8;path=V/'weights/openvla-oft'
    def __init__(self):
        from rlinf.models.embodiment.openvla_oft import get_model
        cfg=OmegaConf.create(dict(model_path=str(self.path),model_type='openvla_oft',implement_version='rlinf',precision='bf16',value_type='action_level',action_dim=7,
            num_action_chunks=8,use_proprio=False,use_film=False,unnorm_key='libero_130_no_noops_trajall',center_crop=True,max_prompt_length=128,vocab_size=32000,hidden_size=4096,
            add_value_head=False,image_size=[224,224],is_lora=False,lora_rank=32,num_images_in_input=1,attn_implementation='flash_attention_2',low_cpu_mem_usage=True,
            trust_remote_code=False,policy_setup='widowx_bridge'))   # False: the classes come from the public code, not from files inside the weight folder
        self.dtype=torch.bfloat16 if A.device=='cuda' else torch.float32
        self.model=get_model(cfg,self.dtype).to(A.device).eval();self.attn=self.model.language_model.config._attn_implementation
    def __call__(self,obs):
        from rlinf.envs.action_utils import prepare_actions
        o={k:obs[k] for k in ('main_images','wrist_images','states','task_descriptions')}
        a,_=self.model.predict_action_batch(env_obs=o,calculate_logprobs=False,calculate_values=False,do_sample=True,temperature=1.6,top_k=-1,top_p=1.0)
        return prepare_actions(a,env_type='libero',model_type='openvla_oft',num_action_chunks=8,action_dim=7)[0]

class Pi05:
    """RPent preset 'libero' (chunk 5, 5 flow steps), the same calls as A_libero_pro/a_eval.py."""
    chunk=5;path=V/'weights/pi05';attn='';dtype='as loaded'
    def __init__(self):
        from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS,build_model_cfg
        from rlinf.models.embodiment.openpi import get_model
        self.model=get_model(build_model_cfg(model_path=str(self.path),emb_cfg=PI05_EMBODIMENTS['libero']),torch_dtype=None).to(A.device).eval()
    def __call__(self,obs):
        o=dict(main_images=np.asarray(obs['main_images']).astype(np.uint8),wrist_images=np.asarray(obs['wrist_images']).astype(np.uint8),extra_view_images=None,
               states=np.asarray(obs['states'],dtype=np.float32),task_descriptions=[str(obs['task_descriptions'][0])])
        a,_=self.model.predict_action_batch(o,mode='eval');return a.detach().cpu().numpy().astype(np.float32)[0]

def start(r):
    # LIBERO draws the place of fixtures (cabinet, stove: several mm) while the simulator is built. RLinf leaves that draw unseeded
    # in its subprocess; here it follows the start, so policies, branches and reruns of one start share one scene.
    np.random.seed(r['env_seed']);random.seed(r['env_seed']);renv=make_env(r);obs,_=renv.reset()
    s=r['policy_seed'];torch.manual_seed(s);np.random.seed(s%2**32);random.seed(s)
    if A.device=='cuda':torch.cuda.manual_seed_all(s)
    return renv,obs

def episode(r,policy,data):
    import look,split
    t0=time.time();renv,obs=start(r);t1=time.time()
    try:
        env=look.Native(renv,r['limit']);env.obs=obs;raw=renv.current_raw_obs[0];text=str(renv.task_descriptions[0])
        from OpenGL import GL;renderer=GL.glGetString(GL.GL_RENDERER);renderer=renderer.decode() if renderer else '';first=sha(np.asarray(obs['main_images']).tobytes());state=sha(env.get_sim_state().tobytes());scene=common.scene(env.sim.model);seen=None;calls=0;think=0.
        assert not env.check_success()
        # Only for the record (is the target of the look the right object?): true place of the requested object. Never given to look, split or policy.
        name=env.obj_of_interest[0];true=[round(float(x),5) for x in env.sim.data.body_xpos[env.env.obj_body_id[name]]]
        if r['branch'] in ('look','split'):
            def save(top):
                import cv2;cv2.imwrite(str(data.root/'shot'/f"{r['eid']}.png"),top.camera.rgb[...,::-1])
            b=look.Bridge(env,text,raw,r['limit']);seen=(look.look if r['branch']=='look' else split.split)(b,save);assert b.steps==env.count==len(env.trace)
        handed=env.count;plan=[]
        while not env.success and env.count<r['limit']:
            if not plan:
                data.beat();t=time.time();plan=list(policy(env.obs));think+=time.time()-t;calls+=1;assert len(plan)==policy.chunk
            env.step(plan.pop(0))
        T=np.asarray(env.trace);assert len(T)==env.count==int(renv.elapsed_steps[0])<=r['limit'] and np.isfinite(T).all()
        assert bool(T[-1,-1])==env.success==bool(env.check_success()) and not T[:-1,-1].any()
        np.savez_compressed(data.root/'trace'/f"{r['eid']}.npz",trace=T)
        return dict(success=int(env.success),steps=env.count,look_steps=handed,look=seen,true_name=name,true_xyz=true,calls=calls,instruction=text,bddl_language=str(env.language_instruction),
            state=state,scene=scene,first_image=first,renderer=renderer,commands=sha(T[:,:7].tobytes()),reset_s=round(t1-t0,2),policy_s=round(think,2),run_s=round(time.time()-t1,2))
    finally:renv.env.close()

def main():
    R=[r for r in common.rows(A.list) if r['policy']==A.policy and r['variant']==A.variant]
    libero_env.LiberoEnv._init_env=local
    data=common.Data(A.data,A.list);policy=(OFT if A.policy=='OpenVLA-OFT' else Pi05)();n=bad=0
    info=dict(machine=os.environ['MACHINE'],host=os.uname()[1],card=A.card if A.device=='cuda' else None,device=A.device,gpu=torch.cuda.get_device_name(A.card) if A.device=='cuda' else '',dtype=str(policy.dtype),attn=policy.attn,torch=torch.__version__,code=common.CODE,list=common.digest(A.list))
    print(json.dumps(info),flush=True)
    for turn in range(2):                        # the second pass picks up faults and cut attempts
        for r in R:
            if n>=A.max:return
            if A.stop and os.path.exists(A.stop):print('asked to stop between episodes',flush=True);return
            k=data.claim(r['eid'])
            if k is None:continue
            try:rec=episode(r,policy,data)
            except Exception:
                data.fail(r['eid'],k,traceback.format_exc()[-3000:]);print('FAULT',r['eid'],traceback.format_exc()[-600:],flush=True);bad+=1
                if bad>=3 or 'CUDA' in traceback.format_exc():sys.exit('card fault or three faults in a row: this worker stops before it uses up more attempts')
                continue
            bad=0
            if A.device=='cuda':info['gpu_gib']=round(torch.cuda.max_memory_allocated()/2**30,2)
            data.done(r['eid'],{**r,**rec,**info,'attempt':k,'time':time.strftime('%F %T%z')});n+=1
            print(time.strftime('%T'),r['eid'],'success',rec['success'],'steps',rec['steps'],'look',rec['look_steps'],'s',rec['run_s'],flush=True)
if __name__=='__main__':main()
