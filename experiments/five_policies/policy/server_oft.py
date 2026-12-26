"""python server_oft.py --name oft-s --sock S : OpenVLA-OFT-S (weights/oft-official) behind proto.py; started by serve.sh with env_policy.sh.
Every step is the one of experiments/robot/libero/run_libero_eval.py of github.com/moojink/openvla-oft at e4287e9; where possible the public
functions are called. get_vla() is not: it writes into the weight folder and allows code from there."""
import argparse,math,os,platform,sys
from pathlib import Path
from types import SimpleNamespace
ARGV,sys.argv=sys.argv,['libero']                     # prismatic/vla/constants.py picks its constants from the command line
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([],'GPU')               # pictures only, on the processor
import proto,torch,transformers,timm
from transformers import AutoConfig,AutoImageProcessor,AutoModelForVision2Seq,AutoProcessor
from experiments.robot import openvla_utils as U,robot_utils as Q
from prismatic.vla import constants as K
R=Path(__file__).resolve().parents[1];W=Path(os.environ['FIVE_HOME'])/'weights/oft-official';COMMIT='e4287e94541f459edc4feabc4e181f537cd569a8'
SPATIAL=['between the plate and the ramekin','next to the ramekin','from table center','on the cookie box','in the top drawer of the wooden cabinet','on the ramekin','next to the cookie box','on the stove','next to the plate','on the wooden cabinet']
OBJECT=['alphabet soup','cream cheese','salad dressing','bbq sauce','ketchup','tomato sauce','butter','milk','chocolate pudding','orange juice']
# The checkpoint has one set of statistics per suite and check_unnorm_key picks it by the suite. The request names no suite; the command tells it.
SUITE={**{f'pick up the black bowl {x} and place it on the plate':'libero_spatial' for x in SPATIAL},**{f'pick up the {x} and place it in the basket':'libero_object' for x in OBJECT}}

def axisangle(q):                                     # libero_utils.py quat2axisangle, on a copy
    q=np.array(q,dtype=np.float64);q[3]=min(1.,max(-1.,q[3]));den=np.sqrt(1.-q[3]*q[3])
    return np.zeros(3) if math.isclose(den,0.) else q[:3]*2.*math.acos(q[3])/den

class Served:
    chunk=8
    def __init__(self):
        assert (K.ROBOT_PLATFORM,K.NUM_ACTIONS_CHUNK,K.ACTION_DIM,K.PROPRIO_DIM,K.ACTION_PROPRIO_NORMALIZATION_TYPE.value)==('LIBERO',8,7,8,'bounds_q99')
        L=[l.rstrip('\n').split('\t') for l in open(R/'policy/files.tsv')];L={f:int(n) for d,m,v,f,n,h in L if d=='oft-official'}   # fetch.py has checked the hashes
        assert torch.cuda.device_count()==1 and L=={f.name:f.stat().st_size for f in W.iterdir()},'files of the weight folder'
        self.cfg=SimpleNamespace(model_family='openvla',pretrained_checkpoint=str(W),use_l1_regression=True,use_diffusion=False,use_film=False,num_images_in_input=2,use_proprio=True,
            center_crop=True,num_open_loop_steps=8,unnorm_key='',load_in_8bit=False,load_in_4bit=False);assert not U.model_is_on_hf_hub(str(W))   # GenerateConfig
        Q.set_seed_everywhere(7)                      # also makes cudnn deterministic, as in the evaluation
        AutoConfig.register('openvla',U.OpenVLAConfig);AutoImageProcessor.register(U.OpenVLAConfig,U.PrismaticImageProcessor)
        AutoProcessor.register(U.OpenVLAConfig,U.PrismaticProcessor);AutoModelForVision2Seq.register(U.OpenVLAConfig,U.OpenVLAForActionPrediction)
        m=AutoModelForVision2Seq.from_pretrained(str(W),torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=False)
        m.vision_backbone.set_num_images_in_input(2);self.m=m.eval().to(U.DEVICE);U._load_dataset_stats(m,str(W))
        self.pp=U.get_proprio_projector(self.cfg,m.llm_dim,proprio_dim=8);self.head=U.get_action_head(self.cfg,m.llm_dim);self.proc=AutoProcessor.from_pretrained(str(W),trust_remote_code=False)
        assert all(type(x).__module__.startswith('prismatic.') for x in (m,self.proc,self.head,self.pp)),'class from outside the public code'
    def reset(self):pass                              # no history
    def act(self,r):
        text=' '.join(r['instruction'].lower().split());suite=SUITE.get(text)
        if suite is None:raise ValueError(f'not a command of libero_spatial or libero_object, so no statistics: {text!r}')
        self.cfg.unnorm_key=suite+'_no_noops'
        # prepare_observation: turned by 180 degrees, JPEG and Lanczos to 224
        o=dict(full_image=U.resize_image_for_policy(r['agentview'][::-1,::-1],224),wrist_image=U.resize_image_for_policy(r['wrist'][::-1,::-1],224),
               state=np.concatenate((r['eef_pos'],axisangle(r['eef_quat']),r['gripper_qpos'])))
        a=Q.get_action(self.cfg,self.m,o,text,processor=self.proc,action_head=self.head,proprio_projector=self.pp,use_film=False)
        a=np.asarray([Q.invert_gripper_action(Q.normalize_gripper_action(x,binarize=True)) for x in a]);assert a.shape==(8,7)            # process_action
        return a,'delta'
def info(s):
    return dict(policy='OpenVLA-OFT-S',chunk=8,mode='delta',weights_sha=proto.weights(W),versions=dict(code=COMMIT,python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
        transformers=transformers.__version__,timm=timm.__version__,tensorflow=tf.__version__,numpy=np.__version__,attention=s.m.language_model.config._attn_implementation,dtype=str(next(s.m.parameters()).dtype)),
        gpu=torch.cuda.get_device_name(0),gpu_gib=round(torch.cuda.memory_allocated()/2**30,2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--name',choices=['oft-s'],default='oft-s');ap.add_argument('--sock',required=True);A=ap.parse_args(ARGV[1:]);s=Served();proto.serve(s,info(s),A.sock)
