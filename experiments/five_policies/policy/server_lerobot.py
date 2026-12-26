"""python server_lerobot.py --name xvla|smolvla --sock S : the LeRobot 0.7.1 evaluation path (lerobot_eval.rollout) behind proto.py.
raw picture and state -> LeRobot's canonical LIBERO observation -> environment steps of the policy -> steps stored with the checkpoint -> select_action -> back."""
import argparse,os
from pathlib import Path
import numpy as np,torch
import proto
from lerobot.configs import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies.factory import get_policy_class,make_pre_post_processors
from lerobot.sim.integrations.libero import canonical_observation
from lerobot.utils.constants import ACTION
W=Path(os.environ['FIVE_HOME'])/'weights'
# folder, control mode of the published command, tokenizer files (original repositories, see files.tsv)
CHOICE=dict(xvla=('xvla','absolute','bart-large'),smolvla=(os.environ.get('SMOLVLA','smolvla-lerobot'),'relative','SmolVLM2-500M-Video-Instruct'))

def stored_formats(policy,file):
    """Give every weight the number format it has in the checkpoint file. The published path gets there by loading the VLM's bfloat16 files first (checked in dtype_check.py)."""
    from safetensors import safe_open
    with safe_open(file,'pt') as f:
        for k,p in policy.state_dict(keep_vars=True).items():
            if k in f.keys():p.data=p.data.to(getattr(torch,{'BF16':'bfloat16','F32':'float32'}[f.get_slice(k).get_dtype()]))
    return policy

class Served:
    def __init__(self,name):
        d,self.control,tok=CHOICE[name];self.path=W/d;tok=str(W/'aux'/tok);cfg=PreTrainedConfig.from_pretrained(self.path);cfg.pretrained_path=self.path;cfg.device='cuda'
        if name=='smolvla':cfg.vlm_model_name=tok;cfg.load_vlm_weights=False      # the checkpoint holds the whole network; only the config of the VLM is read
        self.cfg=cfg;self.policy=get_policy_class(cfg.type).from_pretrained(self.path,config=cfg,strict=True).to('cuda').eval()
        if name=='smolvla':stored_formats(self.policy,self.path/'model.safetensors')
        self.pre,self.post=make_pre_post_processors(policy_cfg=cfg,pretrained_path=str(self.path),preprocessor_overrides={'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':tok}})
        self.env_pre,self.env_post=make_env_pre_post_processors(env_cfg=LiberoEnvConfig(control_mode=self.control),policy_cfg=cfg)
        self.chunk=cfg.n_action_steps;self.mode={'absolute':'absolute','relative':'delta'}[self.control]
    def reset(self):self.policy.reset();self.pre.reset();self.post.reset()
    def act(self,r):
        self.reset();raw=dict(pixels=dict(image=r['agentview'],image2=r['wrist']),robot_state=dict(eef=dict(pos=r['eef_pos'],quat=r['eef_quat']),gripper=dict(qpos=r['gripper_qpos'])))
        o=prepare_canonical_observation({k:v[None] for k,v in canonical_observation(raw).items()});o['task']=[r['instruction']];o=self.pre(self.env_pre(o));A=[]
        with torch.inference_mode():
            for _ in range(self.chunk):                       # one pass of the network, then the queue
                a=self.env_post({ACTION:self.post(self.policy.select_action(o))})[ACTION];A.append(a.to('cpu').numpy()[0])
        return np.stack(A),self.mode
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--name',choices=list(CHOICE),required=True);ap.add_argument('--sock',required=True);A=ap.parse_args()
    s=Served(A.name);import transformers,lerobot
    proto.serve(s,dict(policy={'xvla':'X-VLA','smolvla':'SmolVLA'}[A.name],chunk=s.chunk,mode=s.mode,weights_sha=proto.weights(s.path),
        versions=dict(lerobot=lerobot.__version__,torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__),gpu=torch.cuda.get_device_name(0),gpu_gib=round(torch.cuda.memory_allocated()/2**30,2)),A.sock)
