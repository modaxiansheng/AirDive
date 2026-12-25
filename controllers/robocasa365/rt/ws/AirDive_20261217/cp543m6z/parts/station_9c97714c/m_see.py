"""Metric scene from calibrated RGB-D views. Planar base frame: x forward, y left, z world height.
Nothing here receives object names, poses or joint state from a simulator."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import m_arm as arm
CELL=.005;X0,X1,Y0,Y1=.02,1.30,-1.10,1.10
NX,NY=int(round((X1-X0)/CELL)),int(round((Y1-Y0)/CELL))
def yawmat(quat):
    x,y,z,w=quat;c=1-2*(z*z+y*y);s=2*(z*w+x*y);n=np.hypot(c,s);return np.array([[c,-s,0],[s,c,0],[0,0,n]])/n
def tob(v,p):return (np.asarray(p)-[*v['base'][:2],0.])@yawmat(v['quat'])
def tow(v,p):return np.asarray(p)@yawmat(v['quat']).T+[*v['base'][:2],0.]
def handrot(v):
    """Hand rotation in the base frame."""
    return (Rot.from_quat(v['rot'])*Rot.from_euler('z',-np.pi/2)).as_matrix()
def cloud(v):
    d=np.asarray(v['depth'],float);j,i=np.indices(d.shape,dtype=float);K,T=v['K'],v['T']
    c=np.stack(((i-K[0,2])/K[0,0],(j-K[1,2])/K[1,1],np.ones_like(d)),-1)*d[...,None]
    p=c@T[:3,:3].T+T[:3,3];p[~(np.isfinite(d)&(d>.05)&(d<3.))]=np.nan
    return tob(v,p)
def normals(p):
    a=np.full_like(p,np.nan);b=a.copy();a[:,1:-1]=p[:,2:]-p[:,:-2];b[1:-1]=p[2:]-p[:-2]
    n=np.cross(a,b);l=np.linalg.norm(n,axis=-1,keepdims=True);n=n/np.maximum(l,1e-12)
    return n*np.sign(np.where(n[...,2:]==0,1,n[...,2:]))
def robot(p,v,q,grow=.018):
    """Pixels on the robot itself, from the measured hand pose and its estimated joints."""
    z0=v['base'][2];x=p.reshape(-1,3)-[0,0,z0];bad=~np.isfinite(x).all(1);x=np.where(bad[:,None],9.,x)
    m=np.zeros(len(x),bool)
    for a,b,r in arm.capsules(q):m|=arm.distance(x,a,b)<r+grow+.012
    pos,R=arm.chain(q)[:2]
    if 'hand'in v:pos=tob(v,v['hand'])-[0,0,z0]
    if 'rot'in v:R=handrot(v)
    l=(x-pos)@R
    m|=((l>np.array([-.12,-.05,-.135]))&(l<np.array([.12,.05,.013]))).all(1)&~((l[:,2]>-.03)&(abs(l[:,0])<float(v['opening'])*.04-.004))
    m|=((x[:,0]<.30)&(abs(x[:,1])<.14)&(x[:,2]<.42)&(x[:,2]>-.9)&(x[:,0]<.16))|(x[:,0]<.10)&(abs(x[:,1])<.33)
    return (m|bad).reshape(p.shape[:2])
class Scene:
    """Fused static geometry. Views must share one base pose or carry their own."""
    def __init__(self):self.views=[]
    def add(self,v,q,name='main',ref=None,hold=False):
        ref=ref or v;q=q[0]if isinstance(q,tuple)else q
        p=tow(v,cloud(v));n=normals(cloud(v));m=robot(cloud(v),v,q)
        if hold:                       # payload between and below the fingers is not static scene
            l=(cloud(v).reshape(-1,3)-tob(v,v['hand']))@handrot(v)
            m|=((abs(l[:,0])<.09)&(abs(l[:,1])<.09)&(l[:,2]>-.05)&(l[:,2]<.16)).reshape(m.shape)
        self.views.append(dict(world=p,up=n[...,2],rgb=v['rgb'],mask=~m,name=name,K=v['K'],T=v['T'],depth=v['depth']));self.ref=v
        return self
    def rebase(self,v):self.ref=v
    def points(self,upmin=None):
        P,C,U=[],[],[]
        for w in self.views:
            k=w['mask'];P.append(tob(self.ref,w['world'][k]));C.append(w['rgb'][k]);U.append(w['up'][k])
        return np.concatenate(P),np.concatenate(C),np.concatenate(U)
    def bev(self,zmax,zmin=.4):
        """Highest visible surface under zmax in each cell, its upwardness and colour."""
        P,C,U=self.points();k=(P[:,2]<zmax)&(P[:,2]>zmin)&(P[:,0]>X0)&(P[:,0]<X1)&(P[:,1]>Y0)&(P[:,1]<Y1)
        P,C,U=P[k],C[k],U[k];o=np.argsort(P[:,2]);P,C,U=P[o],C[o],U[o]
        i=((P[:,0]-X0)/CELL).astype(int).clip(0,NX-1);j=((P[:,1]-Y0)/CELL).astype(int).clip(0,NY-1)
        H=np.full((NX,NY),np.nan);H[i,j]=P[:,2];U2=np.zeros((NX,NY));U2[i,j]=U;C2=np.zeros((NX,NY,3),np.uint8);C2[i,j]=C
        seen=np.isfinite(H)
        # Fill only gaps up to about two cells from measured neighbours.
        idx=nd.distance_transform_edt(~seen,return_distances=True,return_indices=True)
        near=idx[0]<=2.3;a,b=idx[1];H=np.where(near,H[a,b],np.nan);U2=np.where(near,U2[a,b],0);C2=np.where(near[...,None],C2[a,b],0)
        return H,U2,C2
def xy(i,j):return np.stack((X0+(np.asarray(i)+.5)*CELL,Y0+(np.asarray(j)+.5)*CELL),-1)
def counter(P,U,lo=.80,hi=1.06):
    k=(U>.97)&(P[:,2]>lo)&(P[:,2]<hi)&(P[:,0]>.25)&(P[:,0]<1.1)&(abs(P[:,1])<1.0)
    if k.sum()<300:return None
    h,e=np.histogram(P[k,2],np.arange(lo,hi+.004,.004));m=e[h.argmax()]+.002
    return float(np.median(P[k,2][abs(P[k,2]-m)<.005]))
def flat_dishes(H,U,base,lo,hi,rmin,rise,rmax=.22):
    """Flat round floors with a raised ring: pans, plates and bowls. Heights are relative to base."""
    out=[];ok=np.isfinite(H)&(U>.955)&(H>base+lo)&(H<base+hi)
    # Narrow bands separate a floor 1-2 mm up from the counter. Wide bands tolerate partly hidden or sloped floors.
    for z,tol in[(z,.004)for z in np.arange(base+lo,base+hi,.004)]+[(z,.0024)for z in np.arange(base+lo,base+hi,.0015)]:
        m=ok&(abs(H-z)<tol)
        if m.sum()<np.pi*(rmin/CELL)**2*.8:continue
        m=nd.binary_closing(m,iterations=1);d=nd.distance_transform_edt(m)
        for _ in range(3):
            i,j=np.unravel_index(d.argmax(),d.shape);r=d[i,j]*CELL
            if r<rmin:break
            ii,jj=np.ogrid[:NX,:NY];D=np.hypot(ii-i,jj-j)*CELL
            if r<=rmax:
                ang=np.arctan2(jj-j,ii-i);sec=((ang+np.pi)/(2*np.pi)*16).astype(int).clip(0,15);up=0;seen=0;tops=[]
                band=(D>r-.004)&(D<r+.055)&np.isfinite(H)
                for s in range(16):
                    t=H[band&(sec==s)]
                    if len(t)<4:continue
                    seen+=1;top=np.quantile(t,.9);tops.append(top);up+=rise[0]+.002<top-z<rise[1]
                f=H[(D<r)&m]
                if seen>=6 and up/seen>=.62 and np.median(tops)-np.median(f)>rise[0]:
                    out.append(dict(center=xy(i,j),r=float(r),floor=float(np.median(f)),rim=float(np.median(tops)),ring=up/seen,seen=seen,ij=(int(i),int(j))))
            d[D<r+.03]=0
    out.sort(key=lambda a:-a['ring']*a['r']);keep=[]
    for a in out:
        if all(np.linalg.norm(a['center']-b['center'])>.08 for b in keep):keep.append(a)
    return keep
def rings(H,base,rmin=.075,rmax=.20,lo=.012,hi=.12,share=.42):
    """Round raised rims seen from above, by circle votes of the thin raised cells: pans and pots, also when their floor lies level with
    the surface around them or is partly hidden behind the near rim. The inside must be lower than the rim and mostly level."""
    from scipy.signal import fftconvolve
    R=np.isfinite(H)&(H>base+lo)&(H<base+hi);thin=R&~nd.binary_opening(R,np.ones((3,3)),iterations=2);out=[]
    if thin.sum()<20:return out
    ii,jj=np.indices(H.shape);T=thin.astype(float);best=[]
    for r in np.arange(rmin,rmax+.001,.005):
        n=int(np.ceil(r/CELL))+2;y,x=np.ogrid[-n:n+1,-n:n+1];d=np.hypot(x,y)*CELL;k=(abs(d-r)<CELL*.9).astype(float);v=fftconvolve(T,k,'same')/k.sum();best.append(v)
    V=np.stack(best);rs=np.arange(rmin,rmax+.001,.005)
    for _ in range(4):
        t,i,j=np.unravel_index(V.argmax(),V.shape);s=float(V[t,i,j]);r=float(rs[t])
        if s<share:break
        D=np.hypot(ii-i,jj-j)*CELL;V[:,D<r+.03]=0
        rim=H[thin&(abs(D-r)<.012)];inner=(D<r-.018);f=H[inner&np.isfinite(H)]
        if len(rim)<8 or len(f)<.25*inner.sum():continue
        floor=float(np.median(f));top=float(np.median(rim))
        if top-floor<.010 or (abs(f-floor)<.010).mean()<.6:continue
        # votes must come from all round, not from one straight edge
        a=np.arctan2(jj-j,ii-i)[thin&(abs(D-r)<.008)];arc=len(np.unique(((a+np.pi)/(2*np.pi)*16).astype(int).clip(0,15)))/16
        if arc<.5:continue
        out.append(dict(center=xy(i,j),r=r,floor=floor,rim=top,ring=s,arc=arc,ij=(int(i),int(j))))
    return out
def ring_fit(q,rmin,rmax):
    """Circle through the outline. Falls back to a consensus fit when a neighbour touches the disc."""
    def fit(x):
        w=np.linalg.lstsq(np.c_[2*x,np.ones(len(x))],(x**2).sum(1),rcond=None)[0];return w[:2],float(np.sqrt(max(0,w[2]+w[0]**2+w[1]**2)))
    w,r=fit(q);e=abs(np.linalg.norm(q-w,axis=1)-r)
    if rmin<r<rmax and np.median(e)<.009 and np.quantile(e,.9)<.02:return w,r,float(np.median(e))
    g=np.random.default_rng(0);best=(0.,None)
    for _ in range(300):
        c,r=fit(q[g.choice(len(q),3,replace=False)])
        if not rmin<r<rmax:continue
        k=abs(np.linalg.norm(q-c,axis=1)-r)<.007;a=np.arctan2(*(q[k]-c).T);arc=len(np.unique((a/(2*np.pi)*24).astype(int)+24*(a<0)))/25
        if arc>best[0]:best=(arc,k)
    if best[1]is None or best[0]<.60:return None,0.,9.
    w,r=fit(q[best[1]]);e=abs(np.linalg.norm(q[best[1]]-w,axis=1)-r);return (w,r,float(np.median(e)))if rmin<r<rmax else(None,0.,9.)
def discs(H,base,rmin=.065,rmax=.18):
    """Low round blobs on the counter, loaded or empty. 'food' marks cells clearly above the rim."""
    out=[];tall=np.isfinite(H)&(H>base+.004)&(H<base+.16);lab,n=nd.label(tall)
    low=np.isfinite(H)&(H>base+.004)&(H<base+.040);lab,n=nd.label(nd.binary_opening(low,iterations=2))
    for s,sl in enumerate(nd.find_objects(lab),1):
        if sl is None:continue
        m=nd.binary_fill_holes(lab[sl]==s);A=m.sum()*CELL**2
        i,j=np.nonzero(m);a=max(np.ptp(i),np.ptp(j))*CELL/2;b=min(np.ptp(i),np.ptp(j))*CELL/2
        if not rmin<a<rmax*2 or b<rmin*.8:continue
        # Fit the outline so a partially hidden disc still gives a usable centre.
        e=m&~nd.binary_erosion(m);ei,ej=np.nonzero(e);q=xy(ei+sl[0].start,ej+sl[1].start)
        w,r,err=ring_fit(q,rmin,rmax)
        if w is None:continue
        A=min(A,(np.linalg.norm(xy(i+sl[0].start,j+sl[1].start)-w,axis=1)<r+CELL).sum()*CELL**2)
        ii,jj=np.indices(H.shape);D=np.linalg.norm(xy(ii,jj)-w,axis=-1)
        ring=H[(D<r)&(D>r-.02)&np.isfinite(H)];rim=float(np.median(ring[ring<base+.045]))if(ring<base+.045).any()else base
        inside=(D<r*.92)&np.isfinite(H);food=inside&(H>rim+.010)
        floor=float(np.quantile(H[inside],.1))
        fl,k=nd.label(nd.binary_opening(food));sizes=nd.sum(fl>0,fl,range(1,k+1))if k else[]
        foods=[fl==(t+1)for t in range(k)if sizes[t]>=8]
        low=None
        if not foods:
            # A flat thing on a deep plate can lie lower than the rim. Then compare with the plate's own flat middle.
            c=H[(D<r*.5)&np.isfinite(H)]
            if len(c)>60:
                f0=float(np.quantile(c,.25));fl,k=nd.label((D<r*.62)&np.isfinite(H)&(H>f0+.008)&(H<rim+.030))
                foods=[g for g in(fl==(t+1)for t in range(k))if g.sum()>=8 and (g&(D<r*.45)).sum()>=.4*g.sum()]
                if foods:low=f0
        out.append(dict(low=low,center=np.asarray(w),r=float(r),err=float(err),rim=rim,floor=floor,foods=foods,cover=float(A/(np.pi*r*r))))
    return out
def blobs(H,support,lo=.010,hi=.35,cells=8,bridge=0):
    """bridge: cells up to this far apart belong together. Image rows are farther apart than one cell, so a thin sloping handle arrives as separate dots."""
    m=np.isfinite(H)&(H>support+lo)&(H<support+hi);lab,n=nd.label(nd.binary_dilation(m,np.ones((3,3)),bridge)if bridge else m);lab=lab*m;out=[]
    for s,sl in enumerate(nd.find_objects(lab),1):
        if sl is None:continue
        k=(lab[sl]==s).sum()
        if k>=cells:g=np.zeros(H.shape,bool);g[sl]=lab[sl]==s;out.append(g)
    return out
def cut_dish(H,base):
    """Side (+1 left, -1 right) on which a low raised thing on the counter runs out of the picture, or 0. A plate there needs a look from further along."""
    known=np.isfinite(H);tall=nd.binary_dilation(known&(H>base+.075),iterations=3);low=known&(H>base+.004)&(H<base+.06);lab,n=nd.label(nd.binary_closing(low,iterations=1)&low);best=(0,0)
    for s,sl in enumerate(nd.find_objects(lab),1):
        i,j=np.nonzero(lab[sl]==s);x=xy(i+sl[0].start,j+sl[1].start);m=x.mean(0)
        if len(i)<60 or not .20<m[0]<.80 or abs(m[1])<.35 or np.ptp(x[:,0])>.36:continue
        g=np.zeros(H.shape,bool);g[sl]=lab[sl]==s
        if (g&tall).any():continue
        d=int(np.sign(m[1]));out=np.zeros_like(g)
        if d>0:out[:,2:]=g[:,:-2]
        else:out[:,:-2]=g[:,2:]
        e=int((out&~known).sum())
        if e>=8 and len(i)>best[0]:best=(len(i),d)
    return best[1]
def front(H,base):
    """Distance of the counter's near edge: the 3% quantile of level cells per lateral column."""
    f=np.isfinite(H)&(abs(H-base)<.008);k=f.sum(0)>15
    return float(X0+CELL*np.median([np.nonzero(f[:,j])[0][:3].mean()for j in np.nonzero(k)[0]]))if k.sum()>30 else .30
def recess(H,U,base,kind,e0=None):
    """Basins behind the counter edge, or an open drawer in front of it. Flat floors clearly below the counter."""
    m=np.isfinite(H)&(U>.96)&(H<base-.045)&(H>base-.42);e0=front(H,base)if e0 is None else e0;X=X0+CELL*(np.arange(NX)+.5)[:,None]
    m&=(X<e0+.035)if kind=='drawer'else(X>e0+.02)
    out=[];used=np.zeros_like(m)
    for _ in range(3):
        k=m&~used
        if k.sum()<100:break
        h,e=np.histogram(H[k],np.arange(base-.42,base-.04,.006));z=e[h.argmax()]+.003;f=k&(abs(H-z)<.007)
        if f.sum()<100:break
        used|=k&(abs(H-z)<.013);lab,n=nd.label(nd.binary_closing(f,iterations=3))
        if kind=='drawer':lab,n=f.astype(int),1   # contents may split one drawer floor
        for s in range(1,n+1):
            g=(lab==s)
            if (g&f).sum()<80:continue
            reg=nd.binary_fill_holes(nd.binary_closing(np.pad(g,20),iterations=14)[20:-20,20:-20])
            inner=float(nd.distance_transform_edt(np.pad(reg,1))[1:-1,1:-1].max()*CELL)     # radius of the largest circle on the floor: a ledge or a handle is a strip
            # The near wall shadows the near floor. Extend through unseen or lower cells, never across the rim.
            free=~(np.isfinite(H)&(H>base-.030))
            for _ in range(int((.15 if kind=='sink'else .08)/CELL)):
                x=np.zeros_like(reg);x[:-1]=reg[1:];reg=reg|(x&free)
            out.append(dict(floor=float(np.median(H[g&f])),region=reg,area=float(reg.sum()*CELL**2),inner=inner))
    return out
def top_of(P,k,lo,gap=.03):
    """Height where the measured surface above lo first breaks. A tap over an object is not part of it."""
    z=np.sort(P[k,2]);z=z[z>lo];b=np.nonzero(np.diff(z)>gap)[0];return float(z[b[0]]if len(b)else z[-1])if len(z)else lo
