"""Clear glass and plastic things on a shelf. The depth picture looks through them, the colour picture shows them.
A patch that lies on the measured shelf or on the wall behind it, but has another colour than the surface around it, is a thing without depth.
Where its lowest pixels meet the shelf plane is its foot; its outline gives width and height at that distance. It is entered as a round body."""
import numpy as np
from scipy import ndimage as nd
import see
def patches(w,ref,sh):
    """Outline patches of one view with foot, radius profile and height in the frame of ref."""
    P=see.tob(ref,w['world']);rgb=w['rgb'].astype(float);z=sh['z'];hi=min(.30,(sh['clear']or .30)+.02);iny=(P[...,1]>sh['y0']+.01)&(P[...,1]<sh['y1']-.01);free=w['mask']&np.isfinite(P).all(-1)
    floor=free&iny&(abs(P[...,2]-z)<.010)&(P[...,0]>sh['front']-.01)&(P[...,0]<sh['back']+.03);wall=free&iny&(P[...,0]>sh['back']-.05)&(P[...,2]>z+.010)&(P[...,2]<z+hi);D=np.zeros(rgb.shape[:2])
    for m in(floor,wall):
        if m.sum()<150:continue
        i,j=np.nonzero(m);A=np.c_[np.ones(len(i)),i/128.-1,j/128.-1];c=rgb[m];k=np.ones(len(i),bool);co=np.zeros((3,3))
        for _ in range(6):                                   # smooth shading of the surface, without what stands before it
            co=np.linalg.lstsq(A[k],c[k],rcond=None)[0];e=np.linalg.norm(c-A@co,axis=1);k=e<max(8.,2.2*np.median(e))
            if k.sum()<60:break
        s=max(5.,np.median(e));D[m]=np.linalg.norm(c-A@co,axis=1)/s
    m=nd.binary_opening((D>4.)&(floor|wall),np.ones((3,3)));lab,n=nd.label(nd.binary_closing(np.pad(m,3),iterations=2)[3:-3,3:-3]);out=[];T,K=w['T'],w['K'];cam=see.tob(ref,T[:3,3]);Rb=see.yawmat(ref['quat']).T@T[:3,:3]
    ray=lambda r,c:Rb@np.array([(c-K[0,2])/K[0,0],(r-K[1,2])/K[1,1],1.])
    block=nd.binary_dilation(~free,iterations=2)
    for t,sl in enumerate(nd.find_objects(lab),1):
        g=lab[sl]==t;a=int(g.sum())
        if a<45:continue
        i,j=np.nonzero(g);i=i+sl[0].start;j=j+sl[1].start;r1=i.max();low=i>=r1-1;fc=float(j[low].mean());d=ray(r1+.5,fc)
        if d[2]>-1e-3:continue
        foot=cam+d*(z-cam[2])/d[2]                          # front of the foot
        if not(sh['front']-.03<foot[0]<sh['back']+.01 and sh['y0']-.02<foot[1]<sh['y1']+.02):continue
        u=foot[:2]-cam[:2];L=np.linalg.norm(u);u=u/L;rows=[]
        for r in range(i.min(),r1+1):
            c=j[i==r]
            if len(c)<3:continue
            rows.append((r,c.min()-.5,c.max()+.5))
        if len(rows)<6:continue
        R=np.array(rows);mid=float(np.median((R[:,1]+R[:,2])/2));half=lambda dist,r:(dist/np.linalg.norm((ray(r,mid))[:2]))*(1./K[0,0])      # metres per pixel across, at this horizontal distance
        w0=float(np.quantile(R[:,2]-R[:,1],.85))*half(L,r1);rad=w0/2/max(.3,1-w0/2/L);dist=L+rad;C=cam[:2]+u*dist;prof=[]
        for r,c0,c1 in rows:
            q=ray(r,mid);h=cam[2]+q[2]*dist/np.linalg.norm(q[:2])-z;prof.append((h,(c1-c0)/2*half(dist,r)))
        prof=np.array(prof);top=float(prof[:,0].max());edge=float(block[i,j].mean())
        if not(.015<rad<.085 and .035<top<.27):continue
        out.append(dict(c=C,rad=rad,top=top,prof=prof,rgb=w['rgb'][i,j],px=a,cut=edge,box=(int(i.min()),int(r1),int(j.min()),int(j.max()))))
    return out
def body(x,z,step=.006):
    """Surface points of the round body, from the outline."""
    h=np.arange(.012,x['top'],step);o=np.argsort(x['prof'][:,0]);r=np.interp(h,x['prof'][o,0],x['prof'][o,1]);r=np.clip(nd.median_filter(r,5,mode='nearest'),.35*x['rad'],x['rad']);out=[]
    for a,b in zip(h,r):
        n=max(10,int(2*np.pi*b/step));t=np.arange(n)*2*np.pi/n;out.append(np.c_[x['c'][0]+b*np.cos(t),x['c'][1]+b*np.sin(t),np.full(n,z+a)])
    for b in np.arange(.004,r[-1],step):n=max(6,int(2*np.pi*b/step));t=np.arange(n)*2*np.pi/n;out.append(np.c_[x['c'][0]+b*np.cos(t),x['c'][1]+b*np.sin(t),np.full(n,z+h[-1])])
    return np.concatenate(out)
def add(S,shs,note=None):
    """Enter the clear things of the newest pictures into the scene. Things that already have depth points are left alone."""
    S.views=[w for w in S.views if w['name']!='ghost'];old=S.ghosts=[];V=S.views[-2:];P=S.points()[0]
    for sh in shs:
        F=[p for w in V for p in patches(w,S.ref,sh)];G=[]
        for p in sorted(F,key=lambda p:(p['cut']>.12,-p['px'])):
            y=next((g for g in G if np.linalg.norm(g['c']-p['c'])<max(.045,.7*(g['rad']+p['rad']))),None)
            if y is None:G.append(dict(p,n=1))
            elif p['cut']<=.12 and y['cut']<=.12:y.update(c=(y['c']*y['n']+p['c'])/(y['n']+1),n=y['n']+1,rad=min(y['rad'],p['rad'])if y['n']==1 else y['rad'],top=(y['top']*y['n']+p['top'])/(y['n']+1))
        for g in G[:4]:
            k=(np.linalg.norm(P[:,:2]-g['c'],axis=1)<g['rad']*.9)&(P[:,2]>sh['z']+.02)&(P[:,2]<sh['z']+g['top'])
            if k.sum()>25:continue                       # a solid thing stands here
            g['z']=sh['z'];old.append(g)
    if old:
        X=np.concatenate([see.tow(S.ref,body(g,g['z']))for g in old]);C=np.concatenate([g['rgb'][np.arange(len(body(g,g['z'])))%len(g['rgb'])]for g in old])
        S.views.append(dict(world=X,up=np.zeros(len(X)),rgb=C,mask=np.ones(len(X),bool),name='ghost',K=V[-1]['K'],T=V[-1]['T'],depth=V[-1]['depth']))
    if note is not None:note['clear_things']=[[*g['c'].round(3).tolist(),round(g['rad'],3),round(g['top'],3),g['n'],round(g['cut'],2)]for g in old]
    return old
