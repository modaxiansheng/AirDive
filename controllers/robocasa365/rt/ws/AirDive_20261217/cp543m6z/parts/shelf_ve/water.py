"""Running water as seen: a thin upright blue streak. Its depth reads the wall behind it, so the place comes from viewing directions.
A vertical line seen from one camera has one compass direction. Two cameras, or one camera and the outlet, give its place."""
import numpy as np
from scipy import ndimage as nd
import see
def streak(v):
    """Compass line (origin xy, direction xy) in world axes and pixel count, or None."""
    c=v['rgb'].astype(int);d=np.asarray(v['depth'],float);p=see.cloud(v);z=v['base'][2]
    blue=(c[...,2]-c[...,0]>30)&(c[...,2]-c[...,1]>8)&(c[...,2]>70);lab,n=nd.label(blue,np.ones((3,3)));best=None
    j,i=np.indices(d.shape,dtype=float);K,T=v['K'],v['T'];r=np.stack(((i-K[0,2])/K[0,0],(j-K[1,2])/K[1,1],np.ones_like(d)),-1)@T[:3,:3].T
    for s,sl in enumerate(nd.find_objects(lab),1):
        m=lab[sl]==s;h,w=m.shape;k=m.sum()
        if h<7 or k<9 or k/h>6.5:continue
        a=r[sl][m];a=a[:,:2]/np.linalg.norm(a[:,:2],axis=1,keepdims=True);u=a.mean(0);u/=np.linalg.norm(u)
        off=np.degrees(np.arcsin(np.clip(a[:,0]*u[1]-a[:,1]*u[0],-1,1)))
        if off.std()>.75:continue
        q=p[sl][m];q=q[np.isfinite(q).all(1)]      # what lies behind must be the sink area
        if len(q)<5 or not(.25<np.median(q[:,0])<1.1 and abs(np.median(q[:,1]))<.8):continue
        if best is None or k>best[2]:best=(T[:2,3].copy(),u,int(k),float(off.std()))
    return best
def stream(views,outlet=None):
    """views: simultaneous frames. outlet: optional xyz in the base frame of the last view. Returns dict(xy, seen, ...) or None."""
    s=[x for x in map(streak,views)if x];ref=views[-1]
    if not s:return None
    if len(s)>=2:
        A=np.array([[x[1][1],-x[1][0]]for x in s]);b=np.array([a@x[0]for a,x in zip(A,s)])
        if abs(np.linalg.det(A[:2]))>.2:
            w=np.linalg.lstsq(A,b,rcond=None)[0];return dict(xy=see.tob(ref,np.r_[w,0])[:2],seen=len(s),how='two views',n=[x[2]for x in s])
    if outlet is None:return dict(xy=None,seen=len(s),how='seen only',n=[x[2]for x in s])
    o,u=s[0][:2];q=see.tow(ref,np.r_[outlet[:2],0])[:2];w=o+u*((q-o)@u)
    return dict(xy=see.tob(ref,np.r_[w,0])[:2],seen=1,how='one view and outlet',off=float(np.linalg.norm(w-q)),n=[s[0][2]])
