"""Separate projected neighbors using observed metric discontinuities."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from airdive.geometry import crop
from scripts import twin_table as table
from airdive.planner import PlanningError

def components(obs,hint):
    p,ok=crop(obs.camera,(0,0,1000,1000))
    z=p[...,2]-obs.table_z
    keep=ok&(z>.0025)&(z<.246)&np.isfinite(p).all(2)
    h,w=keep.shape
    ids=np.full(keep.shape,-1,dtype=np.int32)
    valid=np.flatnonzero(keep)
    ids.ravel()[valid]=np.arange(len(valid))
    if len(valid)<60:return
    src=[];dst=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        a=(slice(0,h-dy),slice(max(-dx,0),w-max(dx,0)))
        b=(slice(dy,h),slice(max(dx,0),w+min(dx,0)))
        o=keep[a]&keep[b]
        y,x=np.where(o)
        acc=np.linalg.norm(p[a][y,x]-p[b][y,x],axis=1)<.009
        src.append(ids[a][y[acc],x[acc]])
        dst.append(ids[b][y[acc],x[acc]])
    u,v=np.concatenate(src),np.concatenate(dst)
    graph=coo_matrix((np.ones_like(u,dtype='u1'),(u,v)),shape=(len(valid),len(valid)))
    _,labels=connected_components(graph,directed=False)
    for k in np.flatnonzero(np.bincount(labels)>=60):
        sel=np.zeros(h*w,bool)
        sel[valid[labels==k]]=True
        sel=sel.reshape(h,w)
        y,x=np.where(sel)
        if np.mean((x*1000>=w*hint[0])&(y*1000>=h*hint[1]) & (x*1000<w*hint[2])&(y*1000<h*hint[3]))<.45:continue
        yield from table.components(p,obs.camera.rgb,sel,obs.table_z)

def source(h,obs,noun,box,prior,compatible,previous_filter=lambda p: True):
    try:return h.choose(prior,box)
    except PlanningError:
        if box is None:raise
    candidates=[v for v in components(obs,box)if compatible(v) and previous_filter(v)]
    # Keep all surviving original hypotheses to avoid turning an ambiguous
    # crop into a single candidate merely by re-rendering disconnected regions.
    merged=list(prior)
    for v in candidates:
        if any(np.linalg.norm(v.xy-p.xy)<.008 and abs(v.height-p.height)<.008 for p in merged):continue
        if np.ptp(v.points[:,2])<.45*v.height:continue
        merged.append(v)
    return h.choose(merged,box)
