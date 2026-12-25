"""First look for another open cabinet when none near the work place holds the thing: turn once around, find enclosed level boards
with things on them in the robot's own pictures, drive there over seen free floor, and keep the way back."""
import heapq
import numpy as np
from scipy import ndimage as nd
import see,enclose,pick
CELL=.05;HALF=5.5;N=int(2*HALF/CELL);BODY=.36
def rot(a):c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
class Wide(see.Scene):
    """Scene with a longer depth range."""
    def add(self,v,q,name='main',far=5.):
        d=np.asarray(v['depth'],float);j,i=np.indices(d.shape,dtype=float);K,T=v['K'],v['T'];p=np.stack(((i-K[0,2])/K[0,0],(j-K[1,2])/K[1,1],np.ones_like(d)),-1)*d[...,None]
        p=p@T[:3,:3].T+T[:3,3];p[~(np.isfinite(d)&(d>.05)&(d<far))]=np.nan;b=see.tob(v,p);m=see.robot(b,v,q)
        self.views.append(dict(world=p,up=see.normals(b)[...,2],rgb=v['rgb'],mask=~m,name=name,K=K,T=T,depth=v['depth']));return self
def boards(P,U,note):
    """Level boards with something close above their front edge and a wall behind, for the four headings square to the start pose. A free counter top has nothing above its edge."""
    out=[]
    for k in range(4):
        R=rot(k*np.pi/2);X=np.c_[P[:,:2]@R,P[:,2]];lv=(U>.95)&(X[:,2]>.30)&(X[:,2]<1.75)&(X[:,0]>.4)&(X[:,0]<4.8)&(abs(X[:,1])<4.5);Q=X[lv]
        h,e=np.histogram(Q[:,2],np.arange(.30,1.76,.006));h=nd.uniform_filter1d(h.astype(float),3)*3;used=np.zeros(len(h),bool)
        for t in np.argsort(-h):
            if h[t]<60:break
            if used[max(0,t-4):t+5].any():continue
            used[t]=True;q=Q[abs(Q[:,2]-e[t]-.003)<.012]
            if len(q)<40:continue
            g=np.zeros((int(5/.03),int(9.2/.03)),bool);a=(q[:,0]/.03).astype(int);b=((q[:,1]+4.6)/.03).astype(int);g[a,b]=True;lab,n=nd.label(nd.binary_closing(np.pad(g,4),iterations=3)[4:-4,4:-4]);l=lab[a,b]
            for s in range(1,n+1):
                w=q[l==s]
                if len(w)<30:continue
                x0,x1=np.quantile(w[:,0],[.03,.98]);y0,y1=np.quantile(w[:,1],[.01,.99]);z=float(np.median(w[:,2]))
                if x1-x0<.10 or not .20<y1-y0<1.6:continue
                B=X[(X[:,1]>y0)&(X[:,1]<y1)&(X[:,0]>x0-.10)&(X[:,0]<x1+.35)];cols=lambda m:len(np.unique((B[m][:,1]/.04).astype(int)))*.04/(y1-y0)
                over=cols((B[:,2]>z+.14)&(B[:,2]<z+.60)&(B[:,0]<x0+.10));wall=cols((B[:,2]>z+.03)&(B[:,2]<z+.35)&(B[:,0]>x0+.14));before=cols((B[:,2]>z+.03)&(B[:,2]<z+.14)&(B[:,0]<x0-.02))
                if over<.45 or wall<.35 or before>.30:continue
                i=(X[:,0]>x0)&(X[:,0]<x1+.05)&(X[:,1]>y0+.01)&(X[:,1]<y1-.01)&(X[:,2]>z+.012)&(X[:,2]<z+.26);out.append(dict(k=k,z=z,x0=float(x0),x1=float(x1),y0=float(y0),y1=float(y1),on=np.nonzero(i)[0],over=round(over,2),wall=round(wall,2)))
    note['boards']=[[a['k'],*[round(a[c],2)for c in('z','x0','x1','y0','y1','over','wall')],len(a['on'])]for a in out];return out
def things(P,C,b):
    """Separate things on one board, in the start frame."""
    i=b['on']
    if len(i)<8:return[]
    p=P[i];o=p[:,:2].min(0)-.05;g=np.zeros((130,130),bool);a=((p[:,:2]-o)/.02).astype(int).clip(0,129);g[a[:,0],a[:,1]]=True;lab,n=nd.label(g,np.ones((3,3)));l=lab[a[:,0],a[:,1]];out=[]
    for s in range(1,n+1):
        q=p[l==s]
        if len(q)>=8 and np.ptp(q[:,:2],axis=0).max()<.30:out.append(dict(pts=q,support=b['z'],rgb=C[i][l==s],board=b))
    return out
def maps(P):
    """Raw obstacles and seen floor on a grid in the start frame."""
    k=(abs(P[:,:2])<HALF-.1).all(1);P=P[k];a=((P[:,:2]+HALF)/CELL).astype(int);n=np.zeros((N,N),int);t=(P[:,2]>.06)&(P[:,2]<1.75);np.add.at(n,(a[t,0],a[t,1]),1);f=np.zeros((N,N),bool);t=P[:,2]<=.04;f[a[t,0],a[t,1]]=True;return n>=3,f
def path(occ,floor,a,b):
    """Cheapest way for a round body. Unseen floor costs more. Around both ends only the raw obstacles count, because a work place touches its counter."""
    D=nd.distance_transform_edt(~occ)*CELL;g=np.stack(np.indices((N,N)),-1)*CELL-HALF+CELL/2;ends=np.minimum(np.linalg.norm(g-a,axis=-1),np.linalg.norm(g-b,axis=-1));ok=(D>BODY)|((ends<.45)&(D>.10));cost=np.where(floor,1.,2.)+np.clip(.60-D,0,.6)*4
    ij=lambda p:tuple(((np.asarray(p)+HALF)/CELL).astype(int));s,e=ij(a),ij(b);best={s:0.};back={};q=[(0.,s)]
    while q:
        c,u=heapq.heappop(q)
        if u==e:break
        if c>best[u]:continue
        for dx in(-1,0,1):
            for dy in(-1,0,1):
                v=(u[0]+dx,u[1]+dy)
                if(dx or dy)and 0<=v[0]<N and 0<=v[1]<N and(ok[v]or v==e):
                    w=c+np.hypot(dx,dy)*cost[v]
                    if w<best.get(v,1e9)-1e-9:best[v]=w;back[v]=u;heapq.heappush(q,(w,v))
    if e not in best:return None
    r=[e]
    while r[-1]!=s:r.append(back[r[-1]])
    r=[np.array(x)*CELL-HALF+CELL/2 for x in r[::-1]];r[0],r[-1]=np.asarray(a,float),np.asarray(b,float);out=[r[0]];i=0
    def clear(p,q):
        x=p+(q-p)*np.linspace(0,1,max(2,int(np.linalg.norm(q-p)/.03)))[:,None];t=((x+HALF)/CELL).astype(int);return ok[t[:,0],t[:,1]].all()
    while i<len(r)-1:
        j=next((j for j in range(len(r)-1,i,-1)if j==i+1 or clear(r[i],r[j])),i+1);out.append(r[j]);i=j
    return out
def turn_to(h,yaw,stage):
    for _ in range(4):
        e=(yaw-h.yaw()+np.pi)%(2*np.pi)-np.pi
        if abs(e)<.03:break
        h.turn(h.yaw()+np.clip(e,-1.5,1.5),stage)
def go(h,xy,stage,lim=None):
    for _ in range(5):
        d=see.tob(h.s,np.r_[xy,0.])[:2]
        if np.linalg.norm(d)<.03:return
        h.drive(d if np.linalg.norm(d)<1.6 else d/np.linalg.norm(d)*1.6,stage)
        if lim is not None and h.gap()<lim:raise pick.Stop('dropped')
        if np.linalg.norm(see.tob(h.s,np.r_[xy,0.])[:2])>np.linalg.norm(d)-.02:break
    if np.linalg.norm(see.tob(h.s,np.r_[xy,0.])[:2])>.08:raise pick.Stop('way blocked')
def search(h,grab,leg,judge,note):
    """True when the robot now stands before another board that holds something like the wanted thing."""
    if getattr(h,'trail',None)or h.budget-h.n<700:return False
    ref={k:np.array(v)for k,v in h.s.items()};yaw0=h.yaw();S=Wide();S.ref=ref;p,R=h.pose();h.follow(np.r_[.26,0.,1.32],h.R0,'fold',tol=.04,rot=.2);h.drive(np.array([-.32,0.]),'step back')
    for k in range(8):
        for c in('left','right'):S.add(grab('round%d'%k,c),h.q,c)
        if k<7:h.turn(h.yaw()+np.pi/4,'look round')
    P,C,U=S.points();B=boards(P,U,note);c=[x for b in B for x in things(P,C,b)];note['far_things']=[[*np.median(x['pts'],0).round(2).tolist(),round(float(np.quantile(x['pts'][:,2],.98)-x['support']),3),x['board']['k']]for x in c]
    tried=leg.setdefault('_far',[]);c=[x for x in c if all(np.linalg.norm(np.median(x['pts'],0)[:2]-t)>.5 for t in tried)];g=np.array([-1.2*enclose.shape(x,leg['item'])-.1*np.linalg.norm(np.median(x['pts'],0)[:2])for x in c]);home=see.tow(ref,np.zeros(3))[:2]
    if len(c)>1 and judge is not None:
        i=np.argsort(-g)[:4]
        for j in i:
            m=enclose.ask(S,c[j],leg['item'],judge);g[j]+=(np.clip(m,-8,8)/2.5 if m is not None else -.5)
        g[[j for j in range(len(c))if j not in i]]-=9
    note['far_total']=np.round(g,2).tolist();occ,floor=maps(P);here=see.tob(ref,np.r_[h.s['base'][:2],0.])[:2]
    for j in np.argsort(-g)[:3]:
        if g[j]<-2.6:break
        b=c[j]['board'];R=rot(b['k']*np.pi/2);x=np.median(c[j]['pts'],0)[:2]@R;y=np.clip((b['y0']+b['y1'])/2,x[1]-.22,x[1]+.22);goal=R@np.array([min(x[0]-.60,b['x0']-.46),y]);w=path(occ,floor,here,goal)
        note.setdefault('far_way',[]).append(None if w is None else[a.round(2).tolist()for a in w])
        if w is None or 2*sum(np.linalg.norm(w[i+1]-w[i])for i in range(len(w)-1))/.017+450>h.budget-h.n:continue
        tried.append(np.median(c[j]['pts'],0)[:2]);W=[see.tow(ref,np.r_[a,0.])[:2]for a in w];h.trail=[home,*W[:-1]];h.trail_yaw=yaw0;turn_to(h,yaw0+b['k']*np.pi/2,'face the cabinet')
        for a in W[1:]:go(h,a,'to the cabinet')
        leg['low']=b['z'];return True
    turn_to(h,yaw0,'face home');go(h,home,'back home');return False
def homeward(h,lim=None):
    """The same way back, then the start heading."""
    t=getattr(h,'trail',None)
    if not t:return
    h.trail=None;h.drive(np.array([-.25,0.]),'leave cabinet')
    for a in t[:0:-1]:go(h,a,'way home',lim)
    turn_to(h,h.trail_yaw,'face home');go(h,t[0],'back home',lim)
