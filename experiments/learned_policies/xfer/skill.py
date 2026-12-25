"""Paired action library. No simulator labels or randomization fields are passed here."""
from time import perf_counter as clock
import numpy as np,cv2,json,subprocess,sys
from unittest.mock import patch
from airdive_v3 import groceries,evaluate
from airdive.planner import PlanningError
import shallow,neck,raw_regions,sensor
from faults import EnvFault
from prepare import H

# The first label in either family is the warmer-color prior (higher R-B, lower G).
FAMILIES=(('alphabet soup','tomato sauce'),('orange juice','milk'),('butter','cream cheese'))
def proposal(o,name,kind):
    named=raw_regions.regions(o).get(name,[])
    pkg=shallow.package(o,name)
    support=groceries.detect(o).get('basket') if kind=='basket' else shallow.locate(o)
    why=[]
    d=dict(image=sensor.image(o),kind=kind,name=name,uncertain=why,count=len(named),raw=named,
           px=0,cap=0,pick=None,target=None)
    if named:
        a=max(named,key=lambda x:x['px'])
        d.update(px=a['px'],cap=a['cap'])
    if not pkg:why.append('no_admissible_package')
    else:d.update(pick=pkg[0]['xy'],size=pkg[0]['size'],height=pkg[0]['height'])
    if support is None:why.append('no_'+kind)
    else:d.update(target=support['xy'],support_size=support['size'])
    if pkg and support and np.all(abs(pkg[0]['xy']-support['xy'])<=support['size']/2+.01):
        why.append('overlap')
    act=None if why else lambda servo:neck.carry(servo,pkg[0],support,o.table_z,np.zeros(2),0,pkg[1])
    return d,act

def layout(p):
    # Consistent image location order, independent of detected label or requested object.
    return tuple(p['center'][::-1])

def library(o,name,kind,query=None):
    # Targets without a partner (ketchup, pudding, dressing) keep the detector label for every controller.
    fam=next((pair for pair in FAMILIES if name in pair),(name,))
    paired=len(fam)==2
    groups=raw_regions.regions(o)
    cs=sorted([dict(c,old=k) for k in fam for c in groups.get(k,[])],key=layout)
    rb=[q['rgb'][0]-q['rgb'][2] for q in cs]
    green=[q['rgb'][1] for q in cs]
    ki=ri=None
    if len(cs)==2 and paired:
        if abs(rb[0]-rb[1])>.002:ki=int(rb[1]>rb[0])
        ri=int(green[1]<green[0]) if green[1]!=green[0] else ki
    info=None
    vi=None
    if len(cs)==2 and paired and query is not None:
        vi,info=choose(o,cs,fam,query)
    sel=dict(N=vi,K=ki,R=vi,U=ki,L=None)
    distinct=len(cs)==2 and len({q['old'] for q in cs})==2
    # Each proposal recomputes the same detector and admissibility. Only identity changes.
    base=groceries.describe
    plans={};fns={}
    for tag,index in sel.items():
        equivalent=next((k for k in plans if sel[k]==index),None)
        if equivalent:
            plans[tag],fns[tag]=plans[equivalent],fns[equivalent]
            continue
        def remap(h,size,colour,cap):
            default=base(h,size,colour,cap)
            if index is None or default not in fam:return default
            d=[np.linalg.norm(np.round(cap,3)-q['rgb'])for q in cs]
            if d[0]==d[1]:return default
            assert min(d)<.00001
            return fam[0] if int(d[1]<d[0])==index else fam[1]
        with patch.object(groceries,'describe',remap):
            plans[tag],fns[tag]=proposal(o,name,kind)
    rec=dict(paired=paired,bank=cs,family=fam,distinct=distinct,rb=rb,green=green,assign_first=sel,plans=plans,model=info)
    return rec,fns

from airdive_v3 import bowls
from prepare import put,digest,read
import rim,os,hashlib,shutil
from pathlib import Path
def infer(rgb,prompt,query):
    f=H/'vision'/(query+'.png'); report=f.with_suffix('.json')
    assert cv2.imwrite(str(f),np.ascontiguousarray(rgb[:,:,::-1]))
    if report.exists():
        s=read(report);assert s['sha']==digest(f) and s['prompt']==prompt
        return dict(s,cache=True)
    model=Path(os.environ['AIRDIVE_GGUF'])
    exe=Path(os.environ['AIRDIVE_LLAMA_SERVER']).with_name('llama-mtmd-cli')
    args=[str(exe),'-m',str(model),'--mmproj',str(model.with_name('mmproj-Qwen3VL-4B-Instruct-F16.gguf')),'--image',str(f),'-p',prompt,'--temp','0','--seed','5811','-t','2','-ngl','0','--device','none','--no-mmproj-offload','-c','2048','-n','5']
    t=clock()
    try:obj=subprocess.run(args,capture_output=True,timeout=3600)
    except (OSError,subprocess.SubprocessError) as ex:raise EnvFault('vision model: '+repr(ex)[:300]) from ex
    secs=clock()-t
    f.with_suffix('.log').write_bytes(obj.stderr)
    if obj.returncode!=0:raise EnvFault('vision model: '+repr(obj.stderr[-700:]))
    response=obj.stdout.decode().strip()
    import re
    z=re.match(r"^\W*([AB])\b",response.upper())
    s=dict(sha=digest(f),prompt=prompt,answer=response,choice='AB'.index(z[1]) if z else None,seconds=secs,cache=False)
    put(report,s)
    return s

def choose(o,cs,fam,query,swap=False):
    crops=[]
    for q in cs:
        y,x=q['box']
        cut=cv2.getRectSubPix(o.camera.rgb,(94,94),(float(x),float(y)))
        crops.append(cv2.resize(cut,(144,144),interpolation=cv2.INTER_LINEAR))
    if swap:crops.reverse()
    s=infer(np.concatenate(crops,axis=1),'These two crops show '+fam[0]+' and '+fam[1]+'. Which crop is the '+fam[0]+'? A is left, B is right. Answer only A or B.',query)
    return s['choice'],s

class Corrected(evaluate.Continuation):
    def move(self,arm,xyz,opening,yaw,phase,**kw):
        super().move(arm,xyz,opening,yaw,phase,**kw)
        if self.done or phase not in ('lower','place'):return
        error=np.array(xyz)-self.env.proprio()[arm].xyz
        if np.linalg.norm(error)>.001:
            change=error*min(1,.006/np.linalg.norm(error))
            super().move(arm,np.array(xyz)+change,opening,yaw,'correct '+phase,dwell=2,tolerance=.002,limit=6)

def mover(pt,dst,side,yaw):
    def move(s):
        bowls.transfer(s,pt,dst,side=side,yaw=yaw)
        return True
    return move

RIM_PROMPT='Choose a grasp point on the bowl rim for a robot arm. A is the yellow side point. B is the cyan near point. Prefer clearance from other objects and a shorter reach. Answer only A or B.'
RIM_SWAPPED='Choose a grasp point on the bowl rim for a robot arm. A is the cyan near point. B is the yellow side point. Prefer clearance from other objects and a shorter reach. Answer only A or B.'
def ask_rim(o,pt,candidates,query,swap=False):
    """Colours, positions and text placement stay with the physical point. swap exchanges only the letters."""
    rgb=o.camera.rgb.copy(); cam=o.camera
    for j,(s,y) in enumerate(candidates):
        xyz=pt+.046*s*np.array([-np.sin(y),np.cos(y),0.])
        ray=cam.K@(cam.T[:3,:3].T@(xyz-cam.T[:3,3]))
        u,v=np.rint(ray[:2]/ray[2]).astype(int)
        col=(255,235,55)if j==0 else (83,245,250)
        cv2.circle(rgb,(u,v),4,col,-1)
        cv2.putText(rgb,('BA' if swap else 'AB')[j],(u-6,v+(-7 if j==0 else 17)),cv2.FONT_HERSHEY_SIMPLEX,.53,col,2)
    h,w=rgb.shape[:2];rgb=cv2.resize(rgb,(int(w*320/h),320))
    return infer(rgb,RIM_SWAPPED if swap else RIM_PROMPT,query)

def dish(o,origin,policy,query):
    a=rim.library(o,origin)
    info=None
    if not a['grips']:return a,None,None
    pt=a['source'];dst=a['destination']
    if policy=='L':
        side,yaw=a['grips']['U'];a.update(choice='U')
        return a,mover(pt,dst,side,yaw),None
    candidates=[a['grips']['K'],a['grips']['R']]
    if policy in 'NR':
        info=ask_rim(o,pt,candidates,query)
    choice=info['choice']if info and info['choice'] is not None else 0
    side,yaw=candidates[choice];a.update(choice=choice)
    return a,mover(pt,dst,side,yaw),info
def execute(obs,env,arm,t0,events,eye,receipt):
    text=' '.join(obs.instruction.strip(' .').lower().split())
    moves=[];key=dict(D='N',X='U',Y='R',W='K',M='L').get(arm,arm)
    servo=(Corrected if key in 'RU' else evaluate.Continuation)(env,t0,moves)
    p=obs.arms['right'].xyz
    servo.move('right',np.r_[-.315,p[1],obs.table_z+.29],1.,0.,'uncover',limit=20,tolerance=.015)
    assert not servo.done
    take=arm in 'DWYXM';query=receipt.split('-')[0]+('-top' if take else '-first')
    kind='plate' if 'bowl' in text else 'basket' if 'basket' in text else 'tray'
    o=obs if kind=='plate' else sensor.project(obs)
    if take:
        top=eye.render(env,obs);eye.frames.append(top)
    else:top=o
    if kind=='plate':final,action,model=dish(top,p,key,query)
    else:
        name=groceries.items(text)[0] if kind=='basket' else shallow.source(text)[0]
        a,f=library(top,name,kind,query if key in 'NR' else None)
        final=a['plans'][key];action=f[key];model=a['model']
    rec=dict(step=env.steps,view=take,image=sensor.image(top),selected=final,model=model,policy=key,decided=clock()-t0)
    eye.log.append(rec)
    fail=None
    if action is None:fail='missing proposal'
    else:
        try:
            if not action(servo):fail='incomplete carry'
        except PlanningError as ex:fail=str(ex)
    return dict(instruction=text,kind=kind,moves=moves,route=[kind],chosen=kind if action else None,failure=fail)
