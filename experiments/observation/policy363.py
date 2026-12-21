"""Pure view/command comparison. Only RGB-D, instruction and robot observations."""
from itertools import combinations
from time import perf_counter,sleep
import numpy as np
import policy361 as prior
from airdive_v3 import bowls
from scripts import libero_overlap as dispatch
from source39 import profiles
# Extend only the vocabulary of the nominal-height selector for the new tasks.
# expand() keeps its four original proposal bands. All policy arms share this change.
prior.PLANES.update(ramekin=.035)
PLANES=prior.PLANES
def cost(v,z,k):return float(abs(v[2]-z-.05-PLANES[k]))
def propose(obs):
    raw=bowls.locate(obs)
    items=prior.expand(obs,raw)
    return raw,items
def extra(obs):
    # Apply identical proposal and refit algorithms to the second look in all three arms.
    raw,items=propose(obs)
    bank=[dict(xyz=x['xyz'],via=x['via'],profile={},supports=x['supports']) for x in items]
    for k,h in PLANES.items():
        for q in profiles(obs,h):
            point=np.r_[q['xy'],q['height']+obs.table_z]
            near=[i for i,y in enumerate(bank) if np.linalg.norm(y['xyz']-point)<.030]
            if len(near)==1:
                bank[near[0]]['profile'][k]=q
            elif not near:
                bank.append(dict(xyz=point,via='refit',profile={k:q},supports={}))
    return bank

def proposal(obs,clause,kind,scene,dst,cloud,action,point):
    return prior.possible(obs,scene,point,dst,clause,cloud,action)
def reconsider(secondary,obs,scene,clause,kind,dst,points,ok,act):
    # No access to annotations, sensor degradation flags, goals or task-specific geometry.
    bank=extra(secondary)
    cloud=dispatch._foreground(secondary)
    eligible=[]
    if kind and dst is not None:
        for i,item in enumerate(bank):
            y=item['xyz']
            plan=proposal(obs,clause,kind,scene,dst,cloud,act,y)
            err=cost(y,obs.table_z,kind)
            uv=[j for j,v in enumerate(points) if np.linalg.norm(v-y)<.030]
            supported=kind in item['profile'] or item['supports'].get(kind,{}).get('match',False)
            item.update(plan=plan,residual=err,links=uv,certified=bool(supported))
            if plan['ok'] and err<=.012 and supported:eligible.append(i)
        eligible.sort(key=lambda i:bank[i]['residual'])
    picked=None
    if eligible and (len(eligible)==1 or bank[eligible[1]]['residual']-bank[eligible[0]]['residual']>.003):
        picked=eligible[0]
    decision=dict(bank=bank,donor_eligible=eligible,donor_index=picked,linked=None,insertable=False)
    if picked is not None:
        entry=bank[picked];y=entry['xyz'];links=entry['links']
        if len(links)==1 and links[0] in ok:
            decision['linked']=links[0]
        elif not links and all(np.linalg.norm(y[:2]-v[:2])>.095 for v in points):
            decision['insertable']=True
    return decision

def run(obs,servo,text,mode,rec,action,view,delay):
    assert mode in ('height','wait','rank','add','refit')
    parsed=bowls._parse(text)
    clause=parsed[0] if parsed else None
    kind=prior.relation(text)
    scene,items=propose(obs);pts=[q['xyz'] for q in items]
    dst=scene['plate'][0] if scene['plate'] else None
    plans=[];ok=[];chosen=None;old=None
    if kind and dst is not None:
        old=bowls._select(scene,clause,obs.table_z)
        cloud=dispatch._foreground(obs)
        plans=[proposal(obs,clause,kind,scene,dst,cloud,action,v)for v in pts]
        ok=[i for i,p in enumerate(plans) if p['ok']]
        ok.sort(key=lambda i:cost(pts[i],obs.table_z,kind))
        chosen=pts[ok[0]] if ok else old
    errors=[cost(pts[i],obs.table_z,kind)for i in ok]
    gap=errors[1]-errors[0] if len(ok)>=2 else None
    pairs=[[i,j] for i,j in combinations(ok,2)
           if np.linalg.norm(pts[i][:2]-pts[j][:2])>.095 and
           not np.allclose(plans[i]['native'],plans[j]['native'],rtol=0,atol=1e-7)]
    cheap=bool(len(ok)<2 or errors[0]>.012 or gap<=.015)
    rec.update(relation=kind,raw=scene,items=items,candidates=pts,feasible=ok,source=chosen,
               reason='height',destination=dst,plans=plans,pairs=pairs,conflict=bool(pairs),cheap=cheap,
               old=old,initial_choice=chosen,errors=errors,gap=gap,extra_s=0.,wait_s=0.,queried=False,
               secondary=None,same_image=False)
    if mode in ('add','rank','refit'):
        t=perf_counter()
        second=obs if mode=='refit' else view()
        dec=reconsider(second,obs,scene,clause,kind,dst,pts,ok,action)
        reason='insufficient'
        if dec['linked'] is not None:
            chosen=pts[dec['linked']];reason='rank_original'
        elif dec['insertable']:
            if mode=='rank':
                reason='novel_prohibited'
            else:
                chosen=dec['bank'][dec['donor_index']]['xyz'];reason='inserted'
        rec.update(source=chosen,secondary=dec,queried=(mode!='refit'),same_image=(mode=='refit'),
                   extra_s=perf_counter()-t,reason=reason)
    elif mode=='wait':
        assert delay>0.
        t=perf_counter();sleep(delay);rec['wait_s']=perf_counter()-t
    if chosen is None or dst is None or kind is None:return False
    opts=prior.pinch(obs,scene,chosen,dst,clause)
    rec['pinch']=opts
    bowls.transfer(servo,chosen,dst,**opts)
    return True
