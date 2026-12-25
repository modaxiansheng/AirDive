"""Zero-training schedule score. Uses the initial picture only (specification section 3).

score() returns, per controller, (tier, key, detail). Within a block look first at the
highest tier, then the lowest key, then the sealed input order. Nothing here sees the
simulator, a success flag or an overhead picture."""
import numpy as np,cv2
from airdive_v3 import bowls,groceries
import sensor,shallow,rim,skill
from faults import EnvFault

def region_pixels(o,pkg):
    """Pixels of the connected region behind the chosen package (same mask and size formula as the detector)."""
    cam=o.camera;dz=cam.T[2,3]-cam.depth-o.table_z;mask=(dz>.005)&(dz<.195)
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for k in range(1,n):
        if stats[k,4]<100:continue
        v,u=np.where(lab==k)
        xy=(np.c_[u,v]-cam.K[:2,2])[:,::-1]*cam.depth[v,u,None]/cam.K[0,0]+cam.T[:2,3]
        lo,hi=np.quantile(xy,[.013,.987],axis=0)
        if np.allclose(hi-lo,pkg['size'],atol=1e-9) and abs(np.quantile(dz[v,u],.987)-pkg['height'])<1e-9:return int(stats[k,4])
    raise AssertionError('chosen region not found')

def clearance(o,bank,grip):
    """The clearance formula of rim.library at the grasp direction of this grip."""
    scene=bowls.locate(o);src=bank['source'];side,yaw=grip
    others=[z[:2] for key in ('bowl','ramekin','cookie','stove','cabinet')for z in scene[key] if np.linalg.norm(z[:2]-src[:2])>.04]
    c=src[:2]+.086*side*np.array([-np.sin(yaw),np.cos(yaw)])
    return float(min([np.linalg.norm(c-e) for e in others]+[.15]))

def agree(a,b):
    """Both answers valid and naming the same physical object (or grasp point) after the exchange."""
    return int(a is not None and b is not None and a==1-b)

class NoPlan(Exception):pass
def controller(f,*a):
    """The controller's own code raising on the first picture means it has no executable plan (tier 3)."""
    try:return f(*a)
    except EnvFault:raise
    except Exception as ex:raise NoPlan(repr(ex)[:300]) from ex

def score(obs,key):
    text=' '.join(obs.instruction.strip(' .').lower().split())
    kind='plate' if 'bowl' in text else 'basket' if 'basket' in text else 'tray'
    out={};calls=[]
    if kind=='plate':
        o=obs;p=obs.arms['right'].xyz
        for c in 'KLN':
            try:bank,move,info=controller(skill.dish,o,p,c,key+'-first')
            except NoPlan as ex:out[c]=(3,0.,dict(plan=False,error=str(ex)));continue
            if not bank['grips']:
                out[c]=(2,0.,dict(plan=False));continue
            if c=='N':
                cand=[bank['grips']['K'],bank['grips']['R']]
                swap=skill.ask_rim(o,bank['source'],cand,key+'-swap',swap=True)
                calls=[info,swap];out[c]=(1,float(agree(info['choice'],swap['choice'])),dict(plan=True,choice=info['choice'],swapped=swap['choice']))
            else:
                g=bank['grips']['K' if c=='K' else 'U']
                out[c]=(1,clearance(o,bank,g),dict(plan=True,grip=g))
        return kind,sensor.image(o),out,calls
    o=sensor.project(obs)
    try:
        name=controller(lambda:groceries.items(text)[0] if kind=='basket' else shallow.source(text)[0])
        rec,fns=controller(skill.library,o,name,kind,key+'-first')
    except NoPlan as ex:return kind,sensor.image(o),{c:(3,0.,dict(plan=False,error=str(ex))) for c in 'KLN'},[]
    pair=rec['paired'] and len(rec['bank'])==2
    if pair:
        _,swap=skill.choose(o,rec['bank'],rec['family'],key+'-swap',swap=True)
        calls=[rec['model'],swap]
    for c in 'KLN':
        plan=rec['plans'][c];d=dict(uncertain=plan['uncertain'],candidates=len(rec['bank']),assign=rec['assign_first'][c])
        if c=='K':v=abs(rec['rb'][0]-rec['rb'][1]) if pair else 0.
        elif c=='L':v=float(region_pixels(o,plan)) if plan['pick'] is not None else 0.
        else:v=float(agree(rec['model']['choice'],swap['choice'])) if pair else 1.
        if c=='N' and pair:d.update(choice=rec['model']['choice'],swapped=swap['choice'])
        out[c]=(3 if fns[c] is None else 1 if pair else 2,float(v),d)
    return kind,sensor.image(o),out,calls

def order(tier,key,index):
    """Sort key: smaller is looked at first."""
    return (-tier,key,index)
