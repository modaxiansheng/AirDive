"""Complementary Start and Stop legends. Compare the lower tail of the
suffix to its own letter baseline to compensate for ring localisation error.
Each crop independently must have enough ink and an unoccluded extent.
"""
import numpy as np
from rectify import mono,read
def baseline(ink):
    # Average two robust baseline estimates, in the rectified grid.
    m=ink.sum(1).cumsum()
    if m[-1]<600:return
    return float(np.mean(np.interp([.93*m[-1],.96*m[-1]],m,np.arange(len(m)))))
def tail(field):
    background=float(np.percentile(field,20))
    scores=[]
    for contrast in (20,30,40,50):
        ink=np.maximum(field.astype(float)-background-contrast,0.)
        if contrast==20 and ink.sum()<4000:return
        rows=np.flatnonzero(ink.sum(1)>max(15,.002*ink.sum()))
        columns=np.flatnonzero(ink.sum(0)>max(15,.002*ink.sum()))
        if not len(rows)or not len(columns):return
        lo,hi=columns[[0,-1]]
        if lo<2 or hi>=field.shape[1]-2 or not 24<=hi-lo<=37:return
        if rows[0]<1 or rows[-1]>=field.shape[0]-1 or not 8<=np.ptp(rows)<=19:return
        split=int(np.rint(lo+.63*(hi-lo)))
        prefix=baseline(ink[:,:split]);suffix=baseline(ink[:,split:])
        if prefix is None or suffix is None:return
        scores.append((int(hi-lo),float(suffix-prefix)))
    return scores
def distinguish(a,b):
    if not a or not b:return
    d=np.asarray([a,b],float)
    ext=np.median(d[:,:,1],axis=1)
    k=int(np.argmin(ext));j=1-k
    if ext[k]>.45 or ext[j]<.60 or ext[j]-ext[k]<.5:return
    if np.min(d[j,:,1]-d[k,:,1])<.25:return
    if np.sum(d[k,:,0]>d[j,:,0])<3 or np.min(d[k,:,0]-d[j,:,0])<0:return
    return k
def choose(v,w,points,proof):
    if len(points)!=2:return
    x=[]
    for pt in points:
        a,u=read(v,w,pt,.011,.0055,.0055,.0005)
        if not np.isfinite(u).all()or u.min()<1 or u.max()>254 or np.max(np.ptp(a.astype(float),axis=2))>18:return
        x.append(tail(mono(a)))
    proof['relative_tail']=x
    return distinguish(*x)
