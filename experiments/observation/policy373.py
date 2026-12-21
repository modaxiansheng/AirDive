"""Live serial routing on primary proposals and optional measured re-fit response."""
from time import perf_counter,sleep
import numpy as np
from itertools import combinations
import rules367,v460
from policy363 import PLANES
from policy363 import propose, proposal, cost, reconsider, bowls, prior, dispatch
def run(obs,servo,text,mode,rec,action,view,delay,second):
    assert mode in ('A','V460','refit','add')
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
    first=rules367.start('A' if mode=='V460' else mode,len(ok),errors[0] if errors else None)
    rec.update(check_s=0.,local_read={})
    if mode=='V460' and first=='refit':
        begin=perf_counter()
        first=v460.choose(obs.camera,second.camera,obs.table_z,PLANES[kind],rec['local_read'])
        rec['check_s']=perf_counter()-begin
        rec['extra_s']=rec['check_s']
    rec.update(route='height',sequence=first,stages=[],refit_s=0.,add_s=0.,read_s=0.,process_s=0.)
    def look(which):
        t=perf_counter()
        alt=second if which=='refit' else view()
        t1=perf_counter()
        dec=reconsider(alt,obs,scene,clause,kind,dst,pts,ok,action)
        y=rec['initial_choice'];reason='insufficient'
        if dec['linked'] is not None:
            y=pts[dec['linked']];reason='rank_original'
        elif dec['insertable']:
            y=dec['bank'][dec['donor_index']]['xyz'];reason='inserted'
        t2=perf_counter()
        read=t1-t if which=='add' else 0.
        rec['stages'].append(dict(which=which,decision=dec,source=y,reason=reason,seconds=t2-t,read_s=read))
        rec[which+'_s']=t2-t
        rec['process_s']+=t2-t-read
        rec['read_s']+=read
        rec.update(route=which,reason=reason,source=y,queried=which=='add',secondary=dec)
        return dec['insertable']
    if first in ('refit','add'):
        begin=perf_counter()
        rec['same_image']=first=='refit'
        inserted=look(first)
        if rules367.escalate(mode,first,inserted):
            rec['sequence']='refit+add'
            look('add')
        rec['extra_s']+=perf_counter()-begin
    chosen=rec['source']
    if chosen is None or dst is None or kind is None:return False
    opts=prior.pinch(obs,scene,chosen,dst,clause)
    rec['pinch']=opts
    bowls.transfer(servo,chosen,dst,**opts)
    return True
