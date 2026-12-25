"""Cooktop and free burners from RGB-D: a raised grate or ring pattern on an otherwise flat work top, round flat caps in it, and a
two-by-two lattice of the measured footprint where no cap is visible. No fixture names or simulator state."""
import numpy as np
from scipy import ndimage as nd
import k_see as see
def disk(r0,r1):
    n=int(np.ceil(r1/see.CELL));y,x=np.mgrid[-n:n+1,-n:n+1];d=np.hypot(x,y)*see.CELL;return (d<=r1)&(d>=r0),np.arctan2(y,x)
def mean(z,k):
    k=k.astype(float);return nd.correlate(z,k/k.sum(),mode='constant',cval=0.)
def footprint(H,b,at=0.,skip=()):
    """Cells whose neighbourhood is textured in height: grates, caps, wells. The robot stands before its work place, so the area must cover the line y=at within 25 cm."""
    f=np.isfinite(H);t=(f&(((H>b+.005)&(H<b+.075))|((H<b-.006)&(H>b-.06)))).astype(float);X=see.xy(*np.indices(H.shape))[...,0]
    tall=nd.binary_dilation(f&(H>b+.09),iterations=3);t[tall|(X>.92)|(X<see.front(H,b)+.03)]=0.
    for c,r in skip:t[np.linalg.norm(see.xy(*np.indices(H.shape))-c,axis=-1)<r]=0.      # things known to stand on the counter
    d=mean(t,np.ones((25,25)));m=nd.binary_opening(nd.binary_closing(np.pad(d>.09,20),iterations=8)[20:-20,20:-20],iterations=9);lab,n=nd.label(m);best=None
    for s in range(1,n+1):
        i,j=np.nonzero(lab==s);p=see.xy(i,j);A=len(i)*see.CELL**2;y0,y1=np.quantile(p[:,1],[.01,.99]);x0,x1=np.quantile(p[:,0],[.01,.99])
        if A<.05 or y1-y0<.22 or x1-x0<.22 or not(y0-.25<at<y1+.25):continue
        if best is None or A>best['area']:best=dict(area=float(A),x0=float(x0),x1=float(x1),y0=float(y0),y1=float(y1),mask=lab==s)
    return best
def glass(H,C,b,at=0.,skip=()):
    """A flat cooktop: the level area in front of the robot whose colour differs from the counter on both sides. Rows and columns that are mostly of this colour bound it."""
    f=np.isfinite(H)&(abs(H-b)<.012);X=see.xy(*np.indices(H.shape));c=C.astype(float)
    for m,r in skip:f&=np.linalg.norm(X-m,axis=-1)>r
    best=None
    for y in(at,at+.12,at-.12,at+.22,at-.22):
        s=f&(X[...,0]>.38)&(X[...,0]<.72)&(abs(X[...,1]-y)<.10)
        if s.sum()<120:continue
        m0=np.median(c[s],0);d0=np.linalg.norm(c-m0,axis=-1)
        if (d0[s]<40).mean()<.55:continue
        for sg in((1,),(-1,),(1,-1)):
            q=f&(np.maximum.reduce([X[...,1]*g for g in sg])>.55 if len(sg)>1 else X[...,1]*sg[0]>.55)&(X[...,0]>.30)&(X[...,0]<.85)
            if q.sum()<150:continue
            m1=np.median(c[q],0)
            if np.linalg.norm(m1-m0)<45:continue
            k=f&(d0<np.linalg.norm(c-m1,axis=-1));k=nd.binary_closing(np.pad(k,16),iterations=10)[16:-16,16:-16];lab,n=nd.label(nd.binary_opening(k,iterations=6));v=lab[s];v=v[v>0]
            if not len(v):continue
            g=nd.binary_fill_holes(lab==np.bincount(v).argmax());i,j=np.nonzero(g);p=see.xy(i,j);x0,x1=np.quantile(p[:,0],[.01,.99]);y0,y1=np.quantile(p[:,1],[.01,.99]);A=len(i)*see.CELL**2;fill=A/((x1-x0)*(y1-y0))
            if .32<y1-y0<1.15 and .28<x1-x0<.66 and fill>.62 and(best is None or fill>best['fill']):best=dict(area=float(A),x0=float(x0),x1=float(x1),y0=float(y0),y1=float(y1),mask=g,fill=float(fill),colour=m0)
    return best
def rings(H,C,b,fp,lat):
    """Painted or raised rings: round marks whose colour differs from the glass, near a lattice place."""
    f=np.isfinite(H)&(H>b-.01)&(H<b+.03);v=np.linalg.norm(C.astype(float)-fp['colour'],axis=-1);m=nd.binary_dilation(f&(v>30));X=see.xy(*np.indices(H.shape));out=[]
    for l in lat:
        best=(0.,None)
        for dx in np.arange(-.09,.091,.01):
            for dy in np.arange(-.09,.091,.01):
                c=l+[dx,dy];i=int((c[0]-see.X0)/see.CELL);j=int((c[1]-see.Y0)/see.CELL)
                for r in np.arange(.055,.131,.0125):
                    a=np.linspace(0,2*np.pi,28,endpoint=False);u=(i+r/see.CELL*np.cos(a)).round().astype(int).clip(0,see.NX-1);w=(j+r/see.CELL*np.sin(a)).round().astype(int).clip(0,see.NY-1);s=m[u,w].mean()-m[((u+i)//2),((w+j)//2)].mean()*.5-.5*np.hypot(dx,dy)
                    if s>best[0]:best=(float(s),c)
        if best[0]>.65:out.append((best[0],best[1],0.))
    out.sort(key=lambda a:-a[0]);keep=[]
    for c in out:
        if all(np.linalg.norm(c[1]-d[1])>.13 for d in keep):keep.append(c)
    return keep
def caps(H,b,fp,lat):
    """Round level spots of 2 cm radius standing out of what lies 4 to 5.5 cm away on nearly all sides."""
    f=np.isfinite(H);z=np.where(f,H-b,-.03).clip(-.04,.10);k,_=disk(0,.0175);h=mean(z,k);v=np.sqrt(np.maximum(0,mean(z*z,k)-h*h));full=mean(f.astype(float),k)
    s=np.zeros(H.shape);high=np.zeros(H.shape);r,a=disk(.036,.055)
    for q in range(12):
        w=r&(((a+np.pi)/(2*np.pi)*12).astype(int).clip(0,11)==q);m=mean(z,w);s+=np.clip((h-m)/.010,-1,1);high=np.maximum(high,m-h)
    s=s/12-v/.008-.8*(1-full);s[(full<.75)|(h<.004)|(h>.055)|(high>.012)|~nd.binary_dilation(fp['mask'],iterations=4)]=-1
    pk=(s==nd.maximum_filter(s,size=15))&(s>.12);o=[]
    for i,j in np.argwhere(pk):
        x=see.xy(i,j)
        if x[0]<fp['x0']+.075 or x[0]>fp['x1']-.03:continue        # the row of knobs lies along the front edge
        g=min(np.linalg.norm(x-l)for l in lat)
        if g>.095:continue                                          # a crossing of the outer frame, not a burner
        s[i,j]-=2.*g
        o.append((float(s[i,j]),x,float(h[i,j])))
    o.sort(key=lambda a:-a[0]);keep=[]
    for c in o:
        if all(np.linalg.norm(c[1]-d[1])>.13 for d in keep):keep.append(c)
    return keep
def discs(H,b,fp,lat):
    """Round bodies of 3 to 4 cm radius standing out of the lower floor around them, crossed by the thin bars of a grate or not."""
    f=np.isfinite(H);z=np.where(f,H-b,0.);floor=nd.percentile_filter(np.where(f&(abs(z)<.05),z,.05),15,size=33)
    m=f&(z>floor+.0035)&(z<.07);wide=nd.binary_opening(m,disk(0,.0125)[0]).astype(float);m=m.astype(float);known=f.astype(float)      # the opening drops bars narrower than 25 mm
    out=[];best=np.full(H.shape,-1.);R=np.zeros(H.shape)
    for r in(.028,.036,.044,.052):
        k,_=disk(0,r);g,a=disk(r+.014,r+.034);i=mean(wide,k);o=mean(m,g);q=[mean(m,g&(((a+np.pi)/(np.pi/2)).astype(int).clip(0,3)==n))for n in range(4)]
        s=i-o-.6*np.maximum(0,np.maximum.reduce(q)-.62)-1.5*(1-mean(known,k));s[~nd.binary_dilation(fp['mask'],iterations=4)]=-1;R[s>best]=r;best=np.maximum(best,s)
    pk=(best==nd.maximum_filter(best,size=21))&(best>.42)
    for i,j in np.argwhere(pk):
        x=see.xy(i,j);l=min(np.linalg.norm(x-q)for q in lat)
        if x[0]<fp['x0']+.075 or x[0]>fp['x1']-.075 or not fp['y0']+.09<x[1]<fp['y1']-.09 or l>.115:continue
        out.append((float(best[i,j]-l),x,float(z[i,j])))
    out.sort(key=lambda a:-a[0]);keep=[]
    for c in out:
        if all(np.linalg.norm(c[1]-d[1])>.13 for d in keep):keep.append(c)
    return keep
def burners(S,note,skip=(),at=0.):
    """[dict(xy, how, top)], best evidence first. top is the height of the grate around the place."""
    P,C,U=S.points();b=see.counter(P,U)
    if b is None:return[],None
    H,_,C2=S.bev(b+.40);mid=at;fp=footprint(H,b,mid,skip);flat=False
    if fp is None or fp['area']<.12 or min(fp['y1']-fp['y0'],fp['x1']-fp['x0'])<.30:
        g=glass(H,C2,b,mid,skip)
        if g is not None:fp,flat=g,True
    if fp is None:note['stove']=None;return[],None
    w,d=fp['y1']-fp['y0'],fp['x1']-fp['x0'];at=lambda v,u:np.array([fp['x0']+v*d,fp['y0']+u*w])
    lat=[at(v,u)for u in((.24,.76)if .45<w<.80 else(.17,.5,.83)if w>=.80 else(.5,))for v in(.32,.55,.75)];more=lat+([at(v,u)for u in(.24,.76)for v in(.32,.55,.75)]if w>=.80 else[]);D=[]if flat else discs(H,b,fp,more)
    c=rings(H,C2,b,fp,lat)if flat else D+([]if sum(s>.6 for s,_,_ in D)>1 else[(.5*s,x,h)for s,x,h in caps(H,b,fp,lat)if all(np.linalg.norm(x-q[1])>.13 for q in D)]);out=[dict(xy=x,how='ring'if flat else'cap',s=s)for s,x,h in c]
    for u in((.25,.75)if w>.34 else(.5,)):
        for v in((.32,.75)if d>.34 else(.5,)):
            x=at(v,u)
            if all(np.linalg.norm(x-o['xy'])>.15 for o in out):out.append(dict(xy=x,how='lattice',s=0.))
    for o in out:
        x=see.xy(*np.indices(H.shape));k=(np.linalg.norm(x-o['xy'],axis=-1)<.10)&np.isfinite(H)&(H<b+.07);o['top']=float(np.quantile(H[k],.97))if k.sum()>30 else b+.03
    for o in out:o['col']=0 if abs(o['xy'][1]-(fp['y0']+fp['y1'])/2)<.09 else 1      # the knobs of a middle column are harder to tell apart
    note['stove']={k:round(v,3)for k,v in fp.items()if np.ndim(v)==0};note['burners']=[[*np.round(o['xy'],3).tolist(),o['how'],round(o['s'],2),round(o['top']-b,3)]for o in out];return out,fp
