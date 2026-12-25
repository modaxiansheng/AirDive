"""One existing wide stance, only after the ordinary lateral command exceeded its budget."""
from .pull import *

def displaced(v,first,dy):
    # Re-express the observed points relative to the proposed base. This is
    # never an additional observation or a substitute for optical registration.
    move=np.r_[0.,dy,0.]@rotation(first['quat']).T
    a=dict(v,base=v['base'].astype(float)+move,hand=v['hand'].astype(float)+move)
    local=move@rotation(v['quat'])
    yes(np.allclose(cloud(a),cloud(v)-local,rtol=0.,atol=1e-10),'projection failed')
    return a,local

def decide(first,prior,old,v,d,k,sign,log):
    ref=rotation(first['quat'])
    shift=lambda a:(a['base']-first['base'])@ref
    x,y,z=k['anchor']
    sy=sign*y
    p=shift(v)
    accumulated=sign*p[1]
    normal=sy-.263
    log.update(normal=float(normal),start=p,side=sign)
    yes(sign in (-1,1) and k['full'] and .446<x<.562 and .20<sy<.59,'new range')
    yes(-.21<=p[0]<=0. and .10<accumulated<.410,'not an inspected lateral side')
    yes(normal>.22 or normal+accumulated>=.410,'ordinary stance in bounds')
    log['intersection']=[max(.036,sy-.316,sy-np.sqrt(.604**2-x*x)),min(.220,.410-accumulated)]
    m=sy-.286
    log.update(alternate=m,destination=accumulated+m,margin=.410-accumulated-m)
    yes(.036<=m<=.220 and -.008<=accumulated+m<.410 and abs(sy-m)<.316 and np.hypot(x,sy-m)<.604,'wide stance out of bounds')
    def requested(frame,obs):
        T=rotation(frame['quat']).T@ref
        opts=[a for a in obs['bars']if sign*(a['anchor']@T+shift(frame))[1]>.040]
        yes(len(opts)==1 and opts[0]['full'],'no unique stable prior')
        return opts[0]
    yes(requested(v,d) is k,'changed candidate')
    k0=requested(prior,old)
    evidence={}
    confirmed=register(v,prior,k0,old,evidence)
    log.update(association=confirmed['difference'],surface_error=evidence['surface_error'])
    yes(norm(confirmed['anchor']-k['anchor'])<.002,'unconfirmed lateral target')
    clear(v,log.setdefault('at_observation',{}))
    x,y,z=cloud(v).reshape(-1,3).T
    route=(sign*y>.158)&(sign*y<m+.21)
    low=route&(x<.192)&(x>-.245)&(z>.018)&(z<1.11)
    high=route&(x<.34)&(x>-.050)&(z>=1.11)&(z<1.385)
    log.update(low=int(low.sum()),high=int(high.sum()))
    yes(not low.any() and not high.any(),'blocked lateral corridor')
    a,offset=displaced(v,first,sign*m)
    bar={**k,**{idx:k[idx]-offset for idx in ('anchor','lo','hi')}}
    r=log['projected']={'face':d['face']-offset[0],'anchor':bar['anchor'],'radius':norm(bar['anchor'][:2])}
    clear(a,r)
    sweep(a,bar,r)
    log.update(eligible=True)
    return float(m)
