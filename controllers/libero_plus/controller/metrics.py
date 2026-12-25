"""Read actual reported poses, excluding wait drift and zero commands."""
import math, numpy as np
def timing(r,t):
    assert t.shape==(r['steps'],15)
    i=r['holds']
    assert np.all(t[:i,2]==1)and np.all(t[i:,2]==0)
    start=t[i-1,3:6] if i else np.asarray(r['origin'])
    a=t[i:]
    nonzero=np.maximum.accumulate(np.linalg.norm(a[:,6:12],axis=1)>1.e-9)
    k=np.flatnonzero((np.linalg.norm(a[:,3:6]-start,axis=1)>=.001)&nonzero)
    active=float(a[k[0],1])if len(k)else None
    progress=None
    for m in r['moves']:
        assert m['at_step']==i
        j=i+m['steps']
        if m['phase']!='uncover' and progress is None:
            initial=t[i-1,3:6] if i else r['origin']
            d=np.linalg.norm(np.asarray(initial)-m['xyz'])-np.linalg.norm(t[i:j,3:6]-m['xyz'],axis=1)
            if (d>=.001).any():progress=float(t[i+np.argmax(d>=.001),1])
        i=j
    assert i==len(t)
    return dict(active_ms=active,progress_ms=progress)
def stats(items):
    x=list(items)
    out=dict(n=len(x),success=sum(r['result']['success']for r in x))
    for k in ('active_ms','progress_ms'):
        values=sorted(math.inf if r[k]is None else r[k] for r in x)
        p=values[math.ceil(.95*len(x))-1]
        out[k]=dict(missing=values.count(math.inf),under_5s=sum(v<5000 for v in values),p95=p if math.isfinite(p)else 'inf')
    return out
