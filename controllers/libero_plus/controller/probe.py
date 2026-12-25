"""Read only archived observations. No simulator, model server or action sink."""
from pathlib import Path
from types import SimpleNamespace
import ast, hashlib, json, math, os, re, sys, time
import cv2, numpy as np
D=Path(__file__).resolve().parent
W=D.parent/'external/raw'
U=Path(__file__).resolve().parent/"src"
sys.path.insert(0,str(U))
from airdive.api import Camera, Observation
from airdive.geometry import crop
from airdive_v3 import bowls as B
cv2.setNumThreads(1)
tableware=B
def read_defs(path, names, env):
    tree=ast.parse((U/path).read_text())
    fs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(fs)==len(names)
    exec(compile(ast.Module(body=fs,type_ignores=[]),str(path),'exec'),env)
read_defs('airdive/adapters/libero.py',{'_support'},globals())
read_defs('scripts/plus_rules.py',{'project'},globals())
read_defs('scripts/plus_visible.py',{'components','normalize'},globals())
visible=SimpleNamespace(normalize=normalize)
read_defs('scripts/plus_ground.py',{'normalize'},globals())
norm=np.linalg.norm
def relation(text):
    parsed=B._parse(normalize(text))
    if not parsed or parsed[1]!='plate' or 'black bowl' not in normalize(text): return None
    clause=parsed[0].strip()
    if re.match(r'^(?:not )?(?:between|on) (?:the )?(?:plate|ramekin)\b',clause) and 'ramekin' in clause:
        if 'not ' in clause: return 'ambiguous'
        if re.match(r'^between (?:the )?(?:plate and (?:the )?ramekin|ramekin and (?:the )?plate)\b',clause):return 'between'
        if re.match(r'^on (?:the )?ramekin\b',clause):return 'on'
        return 'ambiguous'
    return None

def unique(points):
    found=[]
    for p in points:
        if all(norm(p[:2]-v[:2])>.020 for v in found): found.append(p)
    return found
def ring(edge):
    if len(edge)<25:return None
    c,r=B._circle(edge)
    e=float(np.median(abs(norm(edge-c,axis=1)-r)))
    angles=np.sort(np.arctan2(*(edge-c).T[::-1]))
    arc=360-np.degrees(np.diff(np.r_[angles,angles[0]+2*np.pi])).max()
    return dict(center=c,radius_mm=r*1000,median_mm=e*1000,arc_deg=arc,n=len(edge),
                quality=bool(e<=.0035 and arc>=150))
def low_shapes(xyz):
    bowls=[];refs=[];fits=[]
    z=xyz[:,:,2]
    for ix in B._components((z>.036)&(z<.095),minimum=100,grow=2):
        c=xyz[ix];top=np.quantile(c[:,2],.992)
        fit=ring(c[c[:,2]>top-.003,:2])
        if fit is None:continue
        fits.append(fit)
        r=fit['radius_mm'];center=fit['center']
        core=(np.sum((xyz[:,:,:2]-center)**2,axis=2)<.035**2)
        inner=z[core & (z>.002) & (z<.34)]
        depth=top-np.median(inner) if len(inner)>30 else None
        fit.update(z_mm=top*1000,inner=len(inner),gap_mm=None if depth is None else 1000*depth)
        if not fit['quality'] or depth is None or not .007<depth<.055: continue
        if 37<r<47:refs.append(np.r_[center,top])
        if 47<r<61:bowls.append(np.r_[center,top])
    return unique(bowls),unique(refs),fits

def preview(src,dst,refs,origin):
    side=-1 if src[1]>0 else 1
    if abs(src[1])<.08 and abs(dst[1])>.15 and dst[0]>src[0]-.10:
        side=-1 if dst[1]>0 else 1
    if any(norm(v[:2]-(src[:2]+[0.,.086*side]))<.065 for v in refs):side*=-1
    yaw=0.
    if src[0]-origin[0]>.30:yaw,side=np.pi/2,1
    offset=np.array([-np.sin(yaw),np.cos(yaw)])*side*.046
    return dict(approach=np.r_[src[:2]+offset,max(src[2],dst[2])+.105],
                lower=np.r_[src[:2]+offset,src[2]-.026],yaw=yaw)
def choose(text,cam,origin):
    role=relation(text)
    result=dict(role=role,decision='outside',reason='out of scope')
    if role is None:return result
    def reject(reason):
        return dict(result,decision='reject',reason=reason)
    if role=='ambiguous':return reject('unsupported relation')
    if not all(np.isfinite(v).all() for v in (cam.K,cam.T,origin)) or abs(np.linalg.det(cam.K))<1e-8:
        return reject('uncalibrated')
    t=_support(cam)
    o=Observation(text,cam,{},t)
    xyz,valid=crop(cam,(0,0,1000,1000));xyz[...,2]-=t;xyz[~valid]=np.nan
    s=B.locate(o)
    a=B.locate(project(o))
    old={k:list(v) for k,v in s.items()}
    if not old['plate'] or len(old['bowl'])<2:
        for k,v in a.items():
            if len(v)>len(old[k]):old[k]=v
    src=B._select(old,B._parse(normalize(text))[0],t)
    if not old['plate']:src=None
    result.update(initial=src,detections=s,projected=a,plane=t)
    plates=unique(s['plate']+a['plate'])
    if not plates:
        plates=unique([np.r_[xy,h+t] for xy,size,h in components(xyz,.002,.021,70)
                if .10<min(size)<=max(size)<.16 and min(size)>.86*max(size)])
    low,ref,fit=low_shapes(xyz);result.update(fits=fit,plates=plates)
    refs=unique(s['ramekin']+a['ramekin'])
    if not refs:refs=[p+[0.,0.,t]for p in ref]
    result.update(refs=refs)
    if len(refs)!=1 or len(plates)!=1:return reject('multiple references' if max(len(refs),len(plates))>1 else 'missing reference')
    dst=plates[0];p=refs[0]
    if role=='between':
        direction=p[:2]-dst[:2]
        if norm(direction)<1e-6:return reject('overlapping references')
        def aligned(q):
            delta=q[:2]-dst[:2];fraction=(delta@direction)/(direction@direction)
            return .2<=fraction<=.8 and norm(delta-fraction*direction)<=.05
        choices=unique([v+[0,0,t]for v in low if aligned(v)])
        result['eligible']=choices
        if len(choices)!=1:return reject('multiple matches'if choices else 'no depth support')
        if src is not None and aligned(src) and norm(choices[0][:2]-src[:2])<=.020:
            picked=src;why='retain'
        else:picked=choices[0];why='depth proposal'
    else:
        candidates=unique(s['bowl']+a['bowl'])
        choices=[q for q in candidates if .065<=q[2]-t<=.110 and norm(q[:2]-p[:2])<=.035]
        result.update(eligible=choices,nearest_mm=min((1000*norm(q[:2]-p[:2])for q in candidates),default=None))
        if len(choices)>1:return reject('multiple matches')
        if len(choices)==1 and src is not None and norm(choices[0][:2]-src[:2])<.020:
            picked=src;why='retain'
        else:
            near=xyz[np.sum((xyz[:,:,:2]-p[:2])**2,axis=2)<.065**2]
            edge=near[(near[:,2]>.072)&(near[:,2]<.078),:2];cue=ring(edge);result['cue']=cue
            if not cue or not cue['quality'] or not 47<cue['radius_mm']<61 or norm(cue['center']-p[:2])>.035:
                return reject('no reliable local cue')
            if not choices or norm(choices[0][:2]-cue['center'])>.020:
                return reject('center only, height unconfirmed')
            picked=choices[0];why='depth proposal'
    return dict(result,decision=why,reason='geometric check',picked=picked,preview=preview(picked,dst,refs,origin))

def dump(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
sha=lambda x:hashlib.sha256(x).hexdigest()
def first42():
    with (W/'journal.jsonl').open('rb',buffering=0)as f:
        rows=[]
        for line in f:
            ev=json.loads(line)
            if ev['event'] not in ('end','error'):continue
            assert ev['index']==len(rows)
            rows.append((ev['uid'],ev['event']=='end'))
            if len(rows)==42:break
    assert len(rows)==42 and len(set(rows))==42
    return rows
if __name__=='__main__':
    with (D/'decisions.jsonl').open('x')as out:
        for index,(u,valid) in enumerate(first42()):
            rec=dict(index=index,uid=u)
            if valid:
                try:
                    r=json.loads((W/(u+'.json')).read_bytes())
                    p=W/(u+'.npz')
                    assert r['archive']==sha(p.read_bytes())
                    with np.load(p,allow_pickle=False)as archive:
                        vals=[archive[k]for k in ['start','depth','K','T']]
                    assert r['image']==sha(b''.join(x.tobytes()for x in vals))
                    rec.update(image=r['image'],text=r['normalized'])
                    t=time.perf_counter_ns()
                    d=choose(rec['text'],Camera(*vals),np.array(r['origin']))
                    rec.update(ms=(time.perf_counter_ns()-t)/1e6,**d)
                except Exception as exc:rec.update(decision='error',reason=repr(exc))
            else:rec.update(decision='unavailable',reason='prior technical fault')
            print(json.dumps(rec,default=dump,allow_nan=False),file=out)
