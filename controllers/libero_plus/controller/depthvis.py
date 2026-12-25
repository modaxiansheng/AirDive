"""Tableware from metric depth alone. Colour noise, lighting and textures cannot change these measurements.

Heights are metres above the measured table. A vessel is a circular rim at one height with a lower interior.
"""
import numpy as np,cv2
from airdive_v3 import fixtures
from airdive_v3.bowls import _circle
norm=np.linalg.norm
def cloud(obs):return fixtures._scene(obs)[0]
def _span(d):
    a=np.sort(np.arctan2(d[:,1],d[:,0]));return 360-np.degrees(np.diff(np.r_[a,a[0]+2*np.pi]).max())if len(a)>2 else 0.
def rims(obs,rmin=.036,rmax=.064,zlo=.030,zhi=.34,span=185):
    """All horizontal circular rims: list of dict(c=xyz above table,r,span,n). Highest layer of each vessel wins."""
    xyz=cloud(obs);z=xyz[...,2];ok=np.isfinite(z)&(z>zlo-.004)&(z<zhi)&(abs(xyz[...,0])<.5)&(abs(xyz[...,1])<.5)
    if not ok.any():return []
    # Work only on the image window that holds table items. A margin keeps every vessel's interior inside it.
    v,u=np.where(ok);win=np.s_[max(v.min()-4,0):v.max()+30,max(u.min()-4,0):u.max()+5];xyz,z,ok=xyz[win],z[win],ok[win]
    found=[];zz=np.where(ok,z,9.);kernel=np.ones((5,5),np.uint8)
    for top in np.arange(zlo,zhi,.002):
        m=(zz>top-.0045)&(zz<=top)
        if np.count_nonzero(m)<18:continue
        n,lab,st,_=cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8),kernel))
        for k in range(1,n):
            if st[k,4]<18:continue
            a,b,w,h=st[k,:4];box=np.s_[b:b+h,a:a+w];p=xyz[box][m[box]&(lab[box]==k)]
            if len(p)<16 or max(np.ptp(p[:,0]),np.ptp(p[:,1]))<1.4*rmin or np.ptp(p[:,0])>.35 or np.ptp(p[:,1])>.35:continue
            use=p
            for _ in range(4):
                c,r=_circle(use[:,:2]);e=abs(norm(p[:,:2]-c,axis=1)-r);use=p[e<.004]
                if len(use)<16:break
            if len(use)<16 or not rmin<r<rmax or len(use)<.55*len(p):continue
            s=_span(use[:,:2]-c)
            if s<span:continue
            grow=np.s_[max(b-12,0):b+h+30,max(a-12,0):a+w+12];q=xyz[grow];zb=q[...,2];d=norm(q[...,:2]-c,axis=-1)
            above=ok[grow]&(d<r+.006)&(zb>top+.006)
            inner=np.isfinite(zb)&(d<.6*r)
            if above.sum()>.12*len(use)+4 or inner.sum()<12 or np.median(zb[inner])>top-.006:continue
            found.append(dict(c=np.r_[c,np.quantile(use[:,2],.9)],r=float(r),span=float(s),n=len(use),e=float(np.median(abs(norm(use[:,:2]-c,axis=1)-r)))))
    out=[]
    for f in sorted(found,key=lambda f:-f['c'][2]):
        near=[g for g in out if norm(g['c'][:2]-f['c'][:2])<max(g['r'],f['r'])]
        if near:
            g=near[0]
            # Same vessel seen in adjacent layers: keep the best supported ring close to the top.
            if g['c'][2]-f['c'][2]<.007 and f['n']>1.25*g['n']and abs(f['r']-g['r'])<.008:g.update(f)
            continue
        out.append(dict(f))
    return out
def cabinet(xyz):
    """Broad level top at drawer-cabinet height, the side its front faces and its x centre."""
    z=xyz[...,2];best=None
    for p,c,d in fixtures._parts(xyz,(z>.215)&(z<.236),250):
        if not(.17<d[0]<.36 and .10<d[1]<.27):continue
        # The dominant plane only: something standing on the cabinet must not stretch it.
        h=np.median(p[:,2]);q=p[abs(p[:,2]-h)<.004];lo,hi=np.quantile(q,[.01,.99],axis=0)
        if len(q)<200:continue
        if best is None or len(q)>best[3]:best=((lo+hi)/2,-np.sign((lo+hi)[1]),(hi-lo),len(q))
    return best
def bars(obs,debug=None):
    """Three drawer pulls as bars standing out from their own drawer front. Works for open drawers and any colour.

    A pull hidden behind an open drawer is placed from the front face it is mounted on, or from the other closed pull.
    """
    xyz=cloud(obs);cab=cabinet(xyz)
    if cab is None:return []
    c,s,size,_=cab;x,y,z=xyz.transpose(2,0,1);free=np.isfinite(z)
    for f in rims(obs,zhi=.20):free&=~((norm(xyz[...,:2]-f['c'][:2],axis=-1)<f['r']+.012)&(z<f['c'][2]+.01))
    got=[];faces=[]
    for lo,hi in((.030,.070),(.098,.140),(.166,.212)):
        m=free&(z>lo)&(z<hi)&(abs(x-c[0])<.13)&(s*(y-c[1])>.3*size[1])&(s*(y-c[1])<.42)
        bar=face=None
        if m.sum()>=20:
            d=s*y[m];side=abs(x[m]-c[0])>.05;h,e=np.histogram(d[side],np.arange(d.min()-.004,d.max()+.008,.004))
            k=np.flatnonzero(h>=max(6,.2*h.max()))if h.size and h.max()else[]
            if len(k):face=float(e[k[-1]+1])
            cand=[]
            for edge in np.arange(d.min(),d.max()-.004,.004):
                b=m&(s*y>edge)&(abs(x-c[0])<.075)
                for p,mid,dim in fixtures._parts(xyz,b,14):
                    a,q=np.percentile(p,(3,97),axis=0);dim=q-a;v=(a+q)/2
                    if .055<dim[0]<.112 and .004<dim[1]<(.045 if lo>.05 else .05)and .004<dim[2]<(.027 if lo>.05 else .034)and abs(v[0]-c[0])<.03:
                        gap=None if face is None else s*v[1]-face
                        if gap is None or .004<gap<.05:cand.append((len(p),v))
            if cand:bar=max(cand,key=lambda t:t[0])[1]
        got.append(bar);faces.append(face)
        if debug is not None:debug.append((face,None if bar is None else np.round(bar,3).tolist(),int(m.sum())))
    known=[b for b in got if b is not None]
    if not known:return []
    stand=np.median([s*b[1]-f for b,f in zip(got,faces)if b is not None and f is not None]or[.018])
    if not .008<stand<.035:stand=.018
    for i,h in enumerate((.051,.119,.192)):
        if i and got[i]is None and faces[i]is not None:got[i]=np.array([np.median([b[0]for b in known]),s*(faces[i]+stand),h])
    if got[0]is None:return []
    upper=[b for b in got[1:]if b is not None]
    if not upper:return []
    for i,h in((1,.119),(2,.192)):
        if got[i]is None:got[i]=np.array([upper[0][0],upper[0][1],h])
    if np.ptp([v[0]for v in got])>.02:return []
    return [v+[0,0,obs.table_z]for v in got]
