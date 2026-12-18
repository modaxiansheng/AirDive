"""One-token ordinal selection over two RGB-D proposals using an offline vision model."""
from contextlib import contextmanager
import base64,hashlib,json,os,secrets,socket,subprocess,time,sys
from hashlib import sha256
from unittest.mock import patch
from pathlib import Path
import numpy as np
import cv2
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import URLError

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def tile(frame,obj):
    # Use the measured projection of the candidate's midline, with margin for the label.
    cam=frame.camera
    point=np.r_[obj["xy"],frame.table_z+.67*obj["height"]]
    optical=cam.T[:3,:3].T@(point-cam.T[:3,3])
    if optical[2]<=0:raise ValueError("behind camera")
    ui,vi=np.rint((cam.K@optical)[:2]/optical[2]).astype(int)
    span=int(np.ceil(max(obj['size'])*cam.K[0,0]/optical[2]*.91))
    h,w=cam.depth.shape
    if span<12 or ui<span or vi<span or ui+span>w or vi+span>h:raise ValueError("clipped crop")
    patch=cam.rgb[vi-span:vi+span,ui-span:ui+span]
    return cv2.resize(patch,(192,192),interpolation=cv2.INTER_CUBIC)

def board(images):
    if len(images)!=2:raise ValueError('require two candidates')
    return np.concatenate(images,axis=1)

@contextmanager
def offline(root):
    root = Path(root).resolve()
    name='Qwen3VL-4B-Instruct-Q4_K_M'
    model=root/'model'/(name+'.gguf')
    adapter=root/'model'/'mmproj-Qwen3VL-4B-Instruct-F16.gguf'
    binary=root/'llama'/'vulkan'/'llama-server'
    key=secrets.token_hex(20)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    base='http://127.0.0.1:'+str(port)
    env=dict(os.environ,LD_LIBRARY_PATH=str(binary.parent),CUDA_VISIBLE_DEVICES='',GGML_VK_VISIBLE_DEVICES='-1',VK_ICD_FILENAMES='/dev/null',HF_HUB_OFFLINE='1')
    args=[str(binary),'--offline','-m',str(model),'--mmproj',str(adapter),'--no-mmproj-offload',
          '--device','none','-ngl','0','--alias',name,'--host','127.0.0.1','--port',str(port),
          '--api-key',key,'-t','2','-tb','2','-c','2048','-np','1','--cache-ram','0','--no-webui',
          '--image-min-tokens','64','--image-max-tokens','128']
    info=dict(model=name,weights=digest(model),adapter=digest(adapter),binary=digest(binary),threads=2)
    client=build_opener(ProxyHandler({}))
    def request(path,data=None):
        hdr={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
        raw=json.dumps(data).encode() if data else None
        with client.open(Request(base+path,headers=hdr,data=raw),timeout=110)as resp:
            return json.load(resp)
    def predict(img,noun):
        t=time.perf_counter()
        ok,png=cv2.imencode('.png',img[:,:,::-1])
        if not ok:raise RuntimeError('png')
        url='data:image/png;base64,'+base64.b64encode(png).decode()
        text=f'Two product closeups are shown side by side. Read both package labels. Which side shows {noun}? Output L for left, R for right. One letter only.'
        message=dict(role='user',content=[dict(type='image_url',image_url=dict(url=url)),dict(type='text',text=text)])
        data=dict(model=name,messages=[message],temperature=0.,seed=2026,max_tokens=1,grammar="root ::= [LR]",cache_prompt=False,
                  logprobs=True,top_logprobs=2,stream=False)
        ans=request('/v1/chat/completions',data)
        out=ans['choices'][0]
        choice=out['message']['content'].strip()
        assert choice in ('L','R') and ans['usage']['completion_tokens']==1
        return dict(ordinal=0 if choice=='L' else 1,elapsed_ms=1000*(time.perf_counter()-t),usage=ans['usage'],image=hashlib.sha256(png).hexdigest(),tokens=out.get('logprobs'),timings=ans.get('timings'))
    t=time.perf_counter()
    proc=subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
    try:
        while time.perf_counter()-t<85 and proc.poll() is None:
            try:
                if request('/health').get('status')=='ok':break
            except URLError:time.sleep(.3)
        else:raise RuntimeError('offline vision model did not start')
        info['startup_s']=time.perf_counter()-t
        yield info,predict
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def resolve(board,tile,choose,obs,proposals,noun,reverse,rec):
    images=[tile(obs,x)for x in proposals]
    rec['crops']=[sha256(x.tobytes()).hexdigest()for x in images]
    rec['checks']=[]
    for flip in (reverse,not reverse):
        rgb=board(images[::-1] if flip else images)
        reply=choose(rgb,noun)
        vote=reply['ordinal']
        if type(vote)is not int or vote not in (0,1):raise ValueError('invalid ordinal')
        if reply['usage']['completion_tokens']!=1 or reply['timings']['cache_n']!=0:raise ValueError('invalid reply')
        rec['checks'].append(dict(flip=flip,choice=vote^int(flip),reply=reply))
    a,b=rec['checks']
    return a['choice'] if a['choice']==b['choice']else None

def handler(repair,sensor,original,reader,choose,arm,reverse,out):
    def run(obs,servo,goals):
        # A simulated hover has no current post-clearance hand pose. Never
        # send a visual request or choose a package on that speculative path.
        from airdive_v3.evaluate import Preview
        if isinstance(servo,Preview):
            return original(obs,servo,goals)
        if len(goals)!=1 or len(goals[0])==0 or servo.done or any(x['phase']!='uncover'for x in servo.log):
            return original(obs,servo,goals)
        start=time.perf_counter()
        top=sensor.overhead(servo.env,obs)
        known=sensor.detect(top)
        boxes=sorted(repair.package_candidates(top,goals[0]),key=lambda b:tuple(b['xy']))
        # The default path does not move for a tied pair. Leave singletons to the default.
        if len(boxes)!=2 or 'basket'not in known or goals[0] in known:
            return original(obs,servo,goals)
        p=np.asarray([x['xy']for x in boxes]);hand=servo.env.proprio()['right'].xyz[:2]
        if not np.isfinite(p).all() or np.linalg.norm(p[0]-p[1])<.085:return False
        nearest=int(np.argmin(np.linalg.norm(p-hand,axis=1)))
        rec=dict(step=servo.env.steps,noun=goals[0],xy=p.tolist(),hand=hand.tolist(),nearest=nearest,
                 camera=sha256(b''.join(getattr(top.camera,k).tobytes()for k in ('rgb','depth','K','T'))).hexdigest())
        out.append(rec)
        if arm=='B':selected=nearest
        elif arm=='C':
            try:selected=resolve(reader.board,reader.tile,choose,top,boxes,goals[0],reverse,rec)
            except ValueError as exc:
                selected=None;rec['reason']=str(exc)
        else:raise ValueError(arm)
        rec['selected']=selected;rec['decision_ms']=1000*(time.perf_counter()-start)
        if selected is None:return False
        for attempt in range(2):
            if servo.done or sensor.carry(servo,boxes[selected],known['basket'],obs.table_z,np.zeros(2),attempt,known.values()):
                break
        return True
    return run


@contextmanager
def experiment(arm, predict=None, reverse=False):
    """Install the diagnostic inside a single simulator process for one trial."""
    from . import repair

    log = []
    if arm == 'A':
        yield log
        return
    if arm not in ('B', 'C') or (arm == 'C' and not callable(predict)):
        raise ValueError('Use A, B, or C with a local vision predictor for C')
    rank = handler(repair, repair.groceries, repair.package, sys.modules[__name__],
                   predict, arm, bool(reverse), log)
    with patch.object(repair, 'package', rank):
        yield log
