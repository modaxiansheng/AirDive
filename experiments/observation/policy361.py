"""Before motion. No task indices, object states, identity masks or reward feedback."""
from time import perf_counter,sleep
from itertools import combinations
import re
import numpy as np
from airdive_v3 import bowls,fixtures,evaluate as ev
from scripts import libero_overlap as dispatch
from source39 import sectors
PLANES={'cookie':.018,'stove':.030,'drawer':.160,'cabinet':.220}
def relation(text):
    raw=bowls._parse(text)
    if not raw or raw[1]!='plate' or not dispatch._language('bowls',text):return None
    if re.search(r'\b(near|next to|between|other|middle|bottom|second|either|not)\b',raw[0]):return None
    hits=[k for k in PLANES if re.search(r'\b'+k+r'\b',raw[0])]
    return hits[0] if len(hits)==1 else None

def expand(obs,scene):
    # Sweep every support, independently of the instruction. Preserve stock coordinates.
    xyz,_=fixtures._scene(obs)
    z=xyz[...,2]
    found=[dict(xyz=v,via='stock') for v in scene['bowl']]
    for center in (.08,.068,.21,.27):
        band=(abs(z-center)<.014)&np.isfinite(z)
        for ix in bowls._components(band,minimum=28,grow=2):
            p=xyz[ix]
            if len(p)<23:continue
            top=np.quantile(p[:,2],.994)
            edge=p[p[:,2]>=top-.0028,:2]
            if len(edge)<20:continue
            xy,r=bowls._circle(edge)
            if not .046<r<.062:continue
            d=edge-xy;res=abs(np.linalg.norm(d,axis=1)-r)
            ar=sectors(d)
            if ar<4 or np.median(res)>.0028 or np.quantile(res,.90)>.006:continue
            if any(np.linalg.norm(xy-q['xyz'][:2])<.060 for q in found):continue
            rho=np.linalg.norm(xyz[...,:2]-xy,axis=2)
            inside=z[(rho<r*.60)&np.isfinite(z)]
            if len(inside)<20 or not .006<top-np.median(inside)<.056:continue
            if np.mean(inside>top+.005)>.10:continue
            found.append(dict(xyz=np.r_[xy,top+obs.table_z],via='geometry',radius=r,
                              sectors=ar,samples=len(edge),residual=np.median(res),inset=top-np.median(inside)))
    for item in found:
        v=item['xyz']
        dz=v[2]-obs.table_z
        # Count nearby horizontal points in the annular band and angular coverage.
        xy=xyz[...,:2]-v[:2]
        dist=np.linalg.norm(xy,axis=2)
        ring=(dist>.055)&(dist<.095)
        item['supports']={}
        for k,h in PLANES.items():
            mask=ring&(abs(z-h)<.008)
            n=np.count_nonzero(mask)
            sec=sectors(xy[mask]) if n else 0
            height=np.median(z[mask]) if n else None
            ok=abs(dz-h-.050)<.020 and n>=45 and sec>=3 and abs(dz-height-.050)<.013
            item['supports'][k]=dict(visible=n,arcs=sec,z=height,match=bool(ok))
    return found

def pinch(obs,scene,src,dst,text):
    # Same side and angle policy as bowls.handle.
    side=-1 if src[1]>0 else 1
    if abs(src[1])<.08 and abs(dst[1])>.15 and dst[0]>src[0]-.10:side=-1 if dst[1]>0 else 1
    finger=src[:2]+[0.,.086*side]
    if any(np.linalg.norm(v[:2]-finger)<.065 for v in scene['ramekin']):side*=-1
    if 'drawer' in text or src[0]-obs.arms['right'].xyz[0]>.30:return dict(side=1,yaw=np.pi/2)
    return dict(side=side,yaw=0.)

def possible(obs,scene,src,dst,clause,cloud,action):
    kw=pinch(obs,scene,src,dst,clause)
    probe=ev.Preview(None)
    try:bowls.transfer(probe,src,dst,**kw)
    except ev.Hover:pass
    hits=dispatch._evidence(obs,probe,[cloud])
    a=action(*probe.args[:4])
    ok=bool(hits>=9 and np.linalg.norm(src[:2]-dst[:2])>.108)
    return dict(approach=probe.args[1],native=a,hits=hits,ok=ok,**kw)

def supported(items,kind,allowed):
    return [i for i in allowed if items[i]['supports'][kind]['match']]

def run(obs,servo,text,mode,rec,action,view,delay):
    clause=bowls._parse(text)[0] if bowls._parse(text) else None
    kind=relation(text)
    scene=bowls.locate(obs)
    rec.update(relation=kind,raw=scene,candidates=list(scene['bowl']),source=None,extra_s=0.,wait_s=0.,
               queried=False,conflict=False,feasible=[],reason='no relation or destination')
    if kind is None or not scene['plate']:return False
    dst=scene['plate'][0];rec['destination']=dst
    old=bowls._select(scene,clause,obs.table_z)
    src=old
    rec.update(before=old,reason='primary')
    if mode!='frame':
        items=expand(obs,scene)
        pts=[q['xyz'] for q in items];rec.update(items=items,candidates=pts)
        cloud=dispatch._foreground(obs)
        plans=[possible(obs,scene,v,dst,clause,cloud,action) for v in pts]
        ok=[i for i,plan in enumerate(plans) if plan['ok']]
        pairs=[[i,j] for i,j in combinations(ok,2)
               if np.linalg.norm(pts[i][:2]-pts[j][:2])>.095
               and not np.allclose(plans[i]['native'],plans[j]['native'],rtol=0.,atol=1e-7)]
        accepted=supported(items,kind,ok)
        rec.update(plans=plans,feasible=ok,pairs=pairs,conflict=bool(pairs),accepted=accepted)
        if mode=='height':
            if ok:
                index=min(ok,key=lambda i:abs(pts[i][2]-obs.table_z-.05-PLANES[kind]))
                src=pts[index];rec['reason']='height'
        elif len(accepted)==1:
            src=pts[accepted[0]];rec['reason']='supported'
        else:rec['reason']='no unique support, keep primary'
        rec['prior_view']=src
        if pairs and mode=='gated':
            t=perf_counter()
            top=view()
            extra=expand(top,bowls.locate(top))
            seen=supported(extra,kind,range(len(extra)))
            links=[]
            if len(seen)==1:
                y=extra[seen[0]]['xyz']
                links=[i for i in ok if np.linalg.norm(pts[i]-y)<.03]
                if len(links)==1:
                    src=pts[links[0]];rec['reason']='confirmed from above'
            rec.update(queried=True,other_view=extra,extra_accepted=seen,linked=links,extra_s=perf_counter()-t)
        if mode=='wait':
            if not pairs:assert delay==0.
            if delay>0:
                t=perf_counter();sleep(delay)
                rec['wait_s']=perf_counter()-t
    if src is None:return False
    opts=pinch(obs,scene,src,dst,clause)
    rec.update(source=src,pinch=opts)
    bowls.transfer(servo,src,dst,**opts)
    return True
