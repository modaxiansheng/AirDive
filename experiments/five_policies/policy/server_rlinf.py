"""python server_rlinf.py --name pi05|oft-r --sock S : Pi0.5 and OpenVLA-OFT of RLinf behind proto.py. The policy classes are those of ../../learned_policies/run/vla.py.
Pictures and state go through RLinf's own LiberoEnv._wrap_obs, so the model sees what it saw in the last study."""
import argparse,json,os,types
from pathlib import Path
import numpy as np,torch
import proto
from omegaconf import OmegaConf
from rlinf.envs.libero.libero_env import LiberoEnv
W=Path(os.environ['FIVE_HOME'])/'weights';torch.set_grad_enabled(False)

def wrap(r):
    """RLinf's observation for one environment (libero_env.py _extract_image_and_state, _wrap_obs)."""
    raw=dict(agentview_image=r['agentview'],robot0_eye_in_hand_image=r['wrist'],robot0_eef_pos=r['eef_pos'],robot0_eef_quat=r['eef_quat'].copy(),robot0_gripper_qpos=r['gripper_qpos'])
    me=types.SimpleNamespace(task_descriptions=[r['instruction']]);me._extract_image_and_state=lambda o:LiberoEnv._extract_image_and_state(me,o)
    return LiberoEnv._wrap_obs(me,[raw])

def no_shipped_code():
    """RLinf passes trust_remote_code=True to the tokenizer and processor, and transformers then imports processing_prismatic.py from the weight folder. Here: never. The registered classes of the rlinf package are used, any other path stops the server."""
    import importlib
    from transformers import dynamic_module_utils as D
    def refuse(*a,**k):raise RuntimeError(f'Python code of a weight folder was asked for: {a[:2]}')
    ask=D.resolve_trust_remote_code;local=lambda trust,name,has_local,has_remote:ask(False,name,has_local,has_remote)
    for m in ('auto.configuration_auto','auto.tokenization_auto','auto.image_processing_auto','auto.processing_auto','auto.auto_factory'):
        M=importlib.import_module('transformers.models.'+m)
        for n,v in (('resolve_trust_remote_code',local),('get_class_from_dynamic_module',refuse)):
            if hasattr(M,n):setattr(M,n,v)
    D.get_class_from_dynamic_module=refuse;D.get_class_in_module=refuse

class OFT:
    """RLinf model/openvla_oft.yaml with the overrides of libero_130_grpo_openvlaoft.yaml."""
    chunk=8;path=W/'openvla-oft'
    def __init__(self):
        no_shipped_code()
        from rlinf.models.embodiment.openvla_oft import get_model
        cfg=OmegaConf.create(dict(model_path=str(self.path),model_type='openvla_oft',implement_version='rlinf',precision='bf16',value_type='action_level',action_dim=7,
            num_action_chunks=8,use_proprio=False,use_film=False,unnorm_key='libero_130_no_noops_trajall',center_crop=True,max_prompt_length=128,vocab_size=32000,hidden_size=4096,
            add_value_head=False,image_size=[224,224],is_lora=False,lora_rank=32,num_images_in_input=1,attn_implementation='flash_attention_2',low_cpu_mem_usage=True,
            trust_remote_code=False,policy_setup='widowx_bridge'))   # False: the classes come from the public code, not from files inside the weight folder
        self.model=get_model(cfg,torch.bfloat16).to('cuda').eval()
    def __call__(self,obs):
        from rlinf.envs.action_utils import prepare_actions
        o={k:obs[k] for k in ('main_images','wrist_images','states','task_descriptions')}
        a,_=self.model.predict_action_batch(env_obs=o,calculate_logprobs=False,calculate_values=False,do_sample=True,temperature=1.6,top_k=-1,top_p=1.0)
        return prepare_actions(a,env_type='libero',model_type='openvla_oft',num_action_chunks=8,action_dim=7)[0]
class Pi05:
    """RPent preset 'libero' (chunk 5, 5 flow steps), the same calls as A_libero_pro/a_eval.py."""
    chunk=5;path=W/'pi05'
    def __init__(self):
        from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS,build_model_cfg
        from rlinf.models.embodiment.openpi import get_model
        self.model=get_model(build_model_cfg(model_path=str(self.path),emb_cfg=PI05_EMBODIMENTS['libero']),torch_dtype=None).to('cuda').eval()
    def __call__(self,obs):
        o=dict(main_images=np.asarray(obs['main_images']).astype(np.uint8),wrist_images=np.asarray(obs['wrist_images']).astype(np.uint8),extra_view_images=None,
               states=np.asarray(obs['states'],dtype=np.float32),task_descriptions=[str(obs['task_descriptions'][0])])
        a,_=self.model.predict_action_batch(o,mode='eval');return a.detach().cpu().numpy().astype(np.float32)[0]

class Served:
    def __init__(self,name):self.p=(Pi05 if name=='pi05' else OFT)()
    def reset(self):pass                       # neither policy keeps a history
    def act(self,r):
        a=np.asarray(self.p(wrap(r)));assert a.shape==(self.p.chunk,7);return a,'delta'
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--name',choices=['pi05','oft-r'],required=True);ap.add_argument('--sock',required=True);A=ap.parse_args()
    s=Served(A.name);import transformers,rlinf
    proto.serve(s,dict(policy={'pi05':'Pi0.5','oft-r':'OpenVLA-OFT-R'}[A.name],chunk=s.p.chunk,mode='delta',weights_sha=proto.weights(s.p.path),
        versions=dict(torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__),gpu=torch.cuda.get_device_name(0),gpu_gib=round(torch.cuda.memory_allocated()/2**30,2)),A.sock)
