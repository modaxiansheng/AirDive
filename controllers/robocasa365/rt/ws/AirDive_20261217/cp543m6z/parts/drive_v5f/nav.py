"""Drive to the large thing named in the instruction and stop square in front of it.
Scan by turning, floor map from depth, naming by the frozen small Qwen plus size and height, shortest path for the real footprint, docking at the distance measured at the start.
Inputs: instruction, RGB-D of the left and right fixed cameras with calibration, measured base pose. All limits count steps, pictures or grid cells, never seconds."""
import re
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
class Stop(Exception):pass
class Done(Exception):pass
class Over(Stop):pass
# ---------- text ----------
# Usual size of kitchen equipment in metres: width, height of the seen middle, tall unit or not, height above the counter (h), what stands below it (via). General knowledge, no list of starts.
KIND={'fridge':dict(w=(.55,1.4),z=(.5,1.7),tall=1),'refrigerator':dict(w=(.55,1.4),z=(.5,1.7),tall=1),'oven':dict(w=(.45,1.1),z=(.3,1.7),tall=.5),
 'stove':dict(w=(.45,1.3),z=(.3,1.1)),'stovetop':dict(w=(.4,1.3),z=(.75,1.1)),'cooktop':dict(w=(.4,1.3),z=(.75,1.1)),'range hood':dict(w=(.4,1.3),z=(1.2,2.4),via='stove'),'hood':dict(w=(.4,1.3),z=(1.2,2.4),via='stove'),
 'sink':dict(w=(.3,1.2),z=(.6,1.25)),'dishwasher':dict(w=(.4,.9),z=(.2,.9)),'microwave':dict(w=(.3,.95),z=(1.3,1.9),off=5.),'coffee machine':dict(h=(0.27,0.50),w=(.1,.5),z=(.9,1.5)),'coffee maker':dict(h=(0.27,0.50),w=(.1,.5),z=(.9,1.5)),
 'shelves':dict(w=(.25,1.7),z=(1.25,2.3)),'shelf':dict(w=(.25,1.7),z=(1.25,2.3)),
 'toaster':dict(h=(0.15,0.26),w=(.1,.5),z=(.9,1.3)),'toaster oven':dict(h=(0.18,0.36),w=(.25,.7),z=(.9,1.5)),'stand mixer':dict(h=(0.28,0.48),w=(.1,.5),z=(.9,1.5)),'blender':dict(h=(0.28,0.50),w=(.07,.4),z=(.9,1.5)),'electric kettle':dict(h=(0.17,0.30),w=(.08,.4),z=(.9,1.4)),'kettle':dict(h=(0.15,0.30),w=(.08,.4),z=(.9,1.4))}
# Usual length, depth and height of machines that stand on a worktop, each with its spread. Household sizes, spreads set on development pictures.
SIZE={'coffee machine':((.31,.09),(.25,.08),(.34,.04)),'toaster':((.28,.05),(.17,.05),(.20,.025)),'toaster oven':((.46,.07),(.35,.08),(.30,.035)),'electric kettle':((.17,.04),(.14,.04),(.24,.02)),'stand mixer':((.30,.05),(.18,.04),(.335,.03)),'blender':((.18,.05),(.16,.04),(.40,.05))}
SIZE['coffee maker']=SIZE['coffee machine'];SIZE['kettle']=SIZE['electric kettle']
THINGS=['coffee machine','toaster','toaster oven','electric kettle','stand mixer','blender','knife block','paper towel roll','potted plant','utensil holder']
MACHINES=['coffee machine','toaster','toaster oven','electric kettle','stand mixer']
SMALL=['coffee machine','toaster','electric kettle','stand mixer','toaster oven']
SHAPED=['shelves','shelf','sink','coffee machine','coffee maker','toaster','toaster oven','stand mixer','electric kettle','kettle','blender'];THING={'coffee maker':'coffee machine','kettle':'electric kettle'}
def parse(text):
    m=re.fullmatch(r'(?:please )?(?:navigate|drive|go|move) to the ([a-z ]+)',' '.join(text.casefold().split()).strip(' .'))
    return m.group(1)if m and m.group(1)in KIND else None
def accepts(text):return parse(text)is not None
# ---------- geometry ----------
CELL=.06;NTH=16;EDGE=.18         # EDGE is measured again at the start
PIVOT=-.21                      # the base turns about its middle, .21 m behind the arm (robot model)
RECT=[(-.31,0,.28),(-.20,0,.28),(-.11,0,.28),(-.47,.17,.13),(-.47,-.17,.13),(.07,.17,.13),(.07,-.17,.13)]     # discs (x, y, radius) that cover the mobile base and its corners
ROOM=.55                         # half width that the turning base needs beside its middle
SWING=.32                        # arm base to a front beside which the base can turn on the spot
TALL=.14                         # tall fronts leave no room for the arm; the usual stand there is about .3 m
ARM=[(.22,0,.17)]                            # hand and forearm above the counter, checked against things higher than 1 m
def wrap(a):return(a+np.pi)%(2*np.pi)-np.pi
def yawof(q):x,y,z,w=q;return float(np.arctan2(2*(z*w+x*y),1-2*(z*z+y*y)))
def rot(a):c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def cloud(v,far=9.):
    """World points of one picture. Pixels on the robot are left out by their place in the base frame."""
    d=np.asarray(v['depth'],float);j,i=np.indices(d.shape,dtype=float);K,T=v['K'],v['T']
    p=(np.stack(((i-K[0,2])/K[0,0],(j-K[1,2])/K[1,1],np.ones_like(d)),-1)*d[...,None])@T[:3,:3].T+T[:3,3]
    l=(p[...,:2]-v['base'][:2])@rot(yawof(v['quat']));z=p[...,2]
    me=((l[...,0]>-.75)&(l[...,0]<.22)&(abs(l[...,1])<.34)&(z>.02))|((l[...,0]>-.3)&(l[...,0]<.46)&(abs(l[...,1])<.24)&(z>.97)&(z<1.75))
    p[~(np.isfinite(d)&(d>.05)&(d<far))|me]=np.nan;return p
def normals(p):
    a=np.full_like(p,np.nan);b=a.copy();a[:,1:-1]=p[:,2:]-p[:,:-2];b[1:-1]=p[2:]-p[:-2];n=np.cross(b,a);return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-12)
class Map:
    """Grid parallel to the start heading; kitchens are built square, and the robot starts square to a front."""
    def __init__(self,origin,yaw,half=5.4):
        self.o=np.asarray(origin,float);self.R=rot(yaw);self.half=half;self.n=int(2*half/CELL);z=lambda:np.zeros((self.n,self.n),np.int32);self.flat=[]
        self.floor,self.low,self.high=z(),z(),z();self.pts=[];self.old=True
    def to(self,p):return(np.asarray(p,float)-self.o)@self.R
    def back(self,q):return np.asarray(q,float)@self.R.T+self.o
    def ij(self,q):return np.floor((np.asarray(q)+self.half)/CELL).astype(int)
    def add(self,v,keep=True):
        p=cloud(v)
        if keep:
            u=abs(normals(p)[...,2])>.9;u&=np.isfinite(p).all(-1)&(p[...,2]>.6)&(p[...,2]<2.);self.flat.append(np.c_[self.to(p[u][:,:2]),p[u][:,2]].astype(np.float32))
        p=p.reshape(-1,3);p=p[np.isfinite(p).all(1)];g=np.stack(np.meshgrid(np.arange(-.45,.26,.04),np.arange(-.22,.23,.04)),-1).reshape(-1,2)
        p=np.r_[p,np.c_[g@rot(yawof(v['quat'])).T+v['base'][:2],np.zeros(len(g))]]            # where the robot stands there is floor
        q=np.c_[self.to(p[:,:2]),p[:,2]];i=self.ij(q[:,:2]);k=((i>=0)&(i<self.n)).all(1);q,i=q[k],i[k]
        for g,m in((self.floor,q[:,2]<.03),(self.low,(q[:,2]>.06)&(q[:,2]<1.15)),(self.high,(q[:,2]>1.0)&(q[:,2]<1.62))):np.add.at(g,tuple(i[m].T),1)
        self.old=True
        if keep:self.pts.append(q[::2].astype(np.float32))
    def cloud(self):return np.concatenate(self.pts)
    def block(self,q,r=.12):
        """The base was held up here although the map says free."""
        i=self.ij(q);k=int(np.ceil(r/CELL));self.low[max(0,i[0]-k):i[0]+k+1,max(0,i[1]-k):i[1]+k+1]+=5;self.old=True
    def dist(self):
        if self.old:self.dl,self.dh=(nd.distance_transform_edt(g<3)*CELL-CELL/2 for g in(self.low,self.high));self.old=False
    def free(self):
        """For every heading, the cells where the footprint fits, and a cost that prefers seen floor and some distance."""
        self.dist();dl,dh=self.dl,self.dh;known=nd.binary_dilation(self.floor>0,iterations=2)
        ok=np.zeros((NTH,self.n,self.n),bool);cost=np.ones((NTH,self.n,self.n),np.float32)
        for t in range(NTH):
            a=2*np.pi*t/NTH;m=np.full((self.n,self.n),9.)
            for D,S in((dl,RECT),(dh,ARM)):
                for x,y,r in S:m=np.minimum(m,nd.shift(D,(-(x*np.cos(a)-y*np.sin(a))/CELL,-(x*np.sin(a)+y*np.cos(a))/CELL),order=1,mode='constant',cval=0.)-r)
            ok[t]=m>0.;cost[t]+=np.where(m<.12,1.2,0)+np.where(~known,2.,0)
        return ok,cost
    def fits(self,x,y,a,slack=0.):
        """Footprint test at a pose that need not lie on the grid."""
        self.dist()
        for D,S in((self.dl,RECT),(self.dh,ARM)):
            for c,b,r in S:
                i=self.ij((x+c*np.cos(a)-b*np.sin(a),y+c*np.sin(a)+b*np.cos(a)))
                if (i<0).any()or(i>=self.n).any()or D[tuple(i)]<r-slack:return False
        return True
V_STEP,W_STEP=.036,.066          # metres and radians per step at full command, measured in batch cp543n1
def path(M,start,goal):
    """Shortest driving plan over place and heading. Poses are (x,y,a) in the map frame. None when the goal cannot be reached."""
    ok,cost=M.free();N=M.n;t0,t1=(int(round(p[2]/(2*np.pi/NTH)))%NTH for p in(start,goal));s,g=M.ij(start[:2]),M.ij(goal[:2])
    # The robot stands at the start and may stand close to the goal front: open small pockets there.
    for (t,c)in((t0,s),(t1,g)):
        for d in(-1,0,1):ok[(t+d)%NTH,max(0,c[0]-2):c[0]+3,max(0,c[1]-2):c[1]+3]|=c is s or d==0
    idx=np.arange(NTH*N*N).reshape(NTH,N,N);r,c,w=[],[],[]
    for dx,dy in((1,0),(0,1),(1,1),(1,-1)):
        A=(slice(None),slice(0,N-dx),slice(max(0,-dy),N-max(0,dy)));B=(slice(None),slice(dx,N),slice(max(0,dy),N-max(0,-dy)));k=ok[A]&ok[B]
        r.append(idx[A][k]);c.append(idx[B][k]);w.append(np.hypot(dx,dy)*CELL/V_STEP*(cost[A][k]+cost[B][k])/2)
    B=np.roll(idx,-1,0);k=ok&np.roll(ok,-1,0);r.append(idx[k]);c.append(B[k]);w.append(np.full(int(k.sum()),.6*2*np.pi/NTH/W_STEP))
    r,c,w=map(np.concatenate,(r,c,w));G=coo_matrix((w,(r,c)),shape=(idx.size,)*2).tocsr();e=idx[t1,g[0],g[1]];b=idx[t0,s[0],s[1]]
    D,P=dijkstra(G,directed=False,indices=e,return_predecessors=True)
    if not np.isfinite(D[b]):return None
    out=[];x=b
    while x>=0:
        t,i,j=np.unravel_index(x,ok.shape);out.append((-M.half+(i+.5)*CELL,-M.half+(j+.5)*CELL,2*np.pi*t/NTH));x=P[x]
    out[0]=tuple(start);out[-1]=tuple(goal)
    if len(out)<2:out=[tuple(start),tuple(goal)]
    return dict(poses=np.array(out,float),steps=float(D[b]))
def boards(M):
    """Open wall shelves: a thin level board at 1.3 to 1.75 m with free air above its front half. A wall cupboard has the same underside but a face above it."""
    F=np.concatenate(M.flat);F=F[(F[:,2]>1.3)&(F[:,2]<1.75)];C=M.cloud();C=C[(C[:,2]>.95)&(C[:,2]<2.3)];out=[]
    if len(F)<30:return out
    for h in np.arange(1.3,1.74,.03):
        f=F[abs(F[:,2]-h-.015)<=.025]
        if len(f)<30:continue
        g=np.zeros((M.n,M.n),np.int32);i=M.ij(f[:,:2]);i=i[((i>=0)&(i<M.n)).all(1)];np.add.at(g,tuple(i.T),1);m=nd.binary_closing(np.pad(g>=1,3),np.ones((5,5)))[3:-3,3:-3];L,n=nd.label(m)
        for k in range(1,n+1):
            o=np.argwhere(L==k);q=f[L[tuple(np.clip(M.ij(f[:,:2]),0,M.n-1).T)]==k]
            if len(q)<25:continue
            lo,hi=np.quantile(q[:,:2],[.02,.98],axis=0);e=hi-lo;a=int(e.argmax())
            if e[a]>.7:                    # a shelf may join the underside of a wall cupboard: only the stretch without a face over its front edge is kept
                x=q[:,1-a];side=1 if abs(lo[1-a])>abs(hi[1-a])else-1;w=C[(C[:,2]>h+.09)&(C[:,2]<h+.40)&(abs(C[:,1-a]-(hi if side>0 else lo)[1-a])<.10)];E=np.arange(lo[a],hi[a]+.05,.05)
                if len(E)>8:
                    cover=np.histogram(w[:,a],E)[0]>2;L2,k2=nd.label(~nd.binary_closing(np.pad(cover,3),np.ones(4))[3:-3])
                    if k2 and cover.any():
                        u=1+int(np.argmax([(L2==j).sum()for j in range(1,k2+1)]));j=np.where(L2==u)[0];q=q[(q[:,a]>=E[j[0]])&(q[:,a]<=E[j[-1]+1])]
                        if len(q)<25:continue
                        lo,hi=np.quantile(q[:,:2],[.02,.98],axis=0);e=hi-lo;a=a if e[a]>.30 else int(e.argmax())
            if not(.35<e[a]<2.2 and .10<e[1-a]<.52):continue
            z=(C[:,2]>h+.09)&(C[:,2]<h+.40)&(C[:,a]>lo[a]+.04)&(C[:,a]<hi[a]-.04);c=C[z,1-a];b=np.histogram(c,np.linspace(lo[1-a]-.06,hi[1-a]+.06,9))[0]          # what stands over the board, from one long side to the other
            under=int(((C[:,2]>h-.25)&(C[:,2]<h-.06)&(abs(C[:,:2]-(lo+hi)/2)<e/2-.05).all(1)).sum())          # the top of a machine has its body below
            free=[int(b[:5].sum()),int(b[3:].sum())];out.append(dict(z=float(h),mid=(lo+hi)/2,size=e,axis=a,n=len(q),over=min(free),under=under,front=-1 if free[0]<free[1]else 1))
    out.sort(key=lambda x:-x['n']);keep=[]
    for x in out:
        if x['over']+x['under']<.25*x['n']and not any(np.linalg.norm(x['mid']-y['mid'])<.5 for y in keep):keep.append(x)
    return keep
def edges(M,eye):
    """Wall shelves at eye height show only their front edge: a long thin strip with nothing right under or over it. The depth is taken as .39 m, away from the eye."""
    C=M.cloud();out=[];g={}
    for k,(a,b)in dict(on=(1.36,1.47),lo=(1.05,1.31),hi=(1.53,1.85)).items():
        q=np.zeros((M.n,M.n),np.int32);i=M.ij(C[(C[:,2]>a)&(C[:,2]<b)][:,:2]);i=i[((i>=0)&(i<M.n)).all(1)];np.add.at(q,tuple(i.T),1);g[k]=q
    m=(g['on']>=3)&(g['lo']<.15*g['on'])&(g['hi']<.15*g['on'])
    for a in(0,1):
        s=np.ones((9,1)if a==0 else(1,9));L,n=nd.label(nd.binary_closing(np.pad(m,5),s)[5:-5,5:-5],np.ones((3,3)))
        for k in range(1,n+1):
            o=np.argwhere((L==k)&m)
            if len(o)<8:continue
            e=(o.max(0)+1-o.min(0))*CELL
            if e[a]<.55 or e[a]>2.2 or np.quantile(o[:,1-a],.9)-np.quantile(o[:,1-a],.1)>.16/CELL or len(np.unique(o[:,a]))*CELL<.6*e[a]:continue
            p=(np.median(o,0)+.5)*CELL-M.half;p[a]=(o[:,a].min()+o[:,a].max()+1)/2*CELL-M.half;d=np.sign(p[1-a]-eye[1-a]);p[1-a]+=d*.18;e[1-a]=.39;out.append(dict(z=1.39,mid=p,size=e,axis=a,n=int(g['on'][L==k].sum()),over=0,under=0,front=-d,edge=True))
    out.sort(key=lambda x:-x['n']);return out[:4]
def basins(M):
    """Sinks: a level floor 5 to 30 cm under a worktop that lies around it."""
    F=np.concatenate(M.flat);C=M.cloud();top=np.zeros((M.n,M.n),np.int32);low=top.copy();deep=top.copy()
    for g,P in((top,F[(F[:,2]>.86)&(F[:,2]<1.02)]),(deep,F[(F[:,2]>.62)&(F[:,2]<.87)]),(low,C[(C[:,2]>.05)&(C[:,2]<.60)])):i=M.ij(P[:,:2]);i=i[((i>=0)&(i<M.n)).all(1)];np.add.at(g,tuple(i.T),1)
    m=(deep>=2)&(low<2);around=sum((nd.uniform_filter1d((top>=1).astype(np.float32),9,axis=a,origin=o)>.1).astype(int)for a in(0,1)for o in(-4,4));L,n=nd.label(nd.binary_closing(m&(around>=2),iterations=1));out=[]
    for k in range(1,n+1):
        o=np.argwhere(L==k)
        if len(o)<8:continue
        lo,hi=o.min(0),o.max(0)+1;e=(hi-lo)*CELL;w=int(deep[L==k].sum())
        if e.max()>1.2 or e.min()<.12:continue
        out.append(dict(mid=(lo+hi)/2*CELL-M.half,size=e,n=w,around=float(around[L==k].mean())))
    out.sort(key=lambda x:-x['n']);return out
FINE=.03
def machines(M):
    """Things of 12 to 50 cm that stand on a worktop: groups of points over the seen worktop, with place, width, depth and height."""
    F=np.concatenate(M.flat);C=M.cloud();N=int(2*M.half/FINE);ij=lambda q:np.floor((q+M.half)/FINE).astype(int);top=np.zeros((N,N),np.int32);solid=top.copy()
    f=F[(F[:,2]>.86)&(F[:,2]<1.0)];i=ij(f[:,:2]);k=((i>=0)&(i<N)).all(1);np.add.at(top,tuple(i[k].T),1);deck=float(np.median(f[:,2]))if len(f)else .92
    work=nd.binary_closing(np.pad(top>=1,25),nd.generate_binary_structure(2,1),iterations=11)[25:-25,25:-25]                     # the worktop goes on under and behind the things
    c=C[(C[:,2]>deck+.045)&(C[:,2]<deck+.45)];i=ij(c[:,:2]);k=((i>=0)&(i<N)).all(1);c,i=c[k],i[k];k=nd.binary_dilation(work,iterations=2)[tuple(i.T)];c,i=c[k],i[k];np.add.at(solid,tuple(i.T),1)
    m=solid>=2;L,n=nd.label(m,np.ones((3,3)));lab=L[tuple(i.T)];out=[]
    for k in range(1,n+1):
        q=c[lab==k]
        if len(q)<25:continue
        lo,hi=np.quantile(q,[.01,.99],axis=0);e=hi-lo;h=hi[2]-deck
        if h<.11 or e[:2].max()<.06 or e[:2].max()>.75 or(e[:2].min()<.05 and e[:2].max()>.30):continue
        for w in[z for y in necks(q)for z in parts(y,deck)]:
            if len(w)<25:continue
            lo,hi=np.quantile(w,[.01,.99],axis=0);out.append(dict(mid=(lo[:2]+hi[:2])/2,lo=lo,hi=hi,size=(hi-lo)[:2],h=float(hi[2]-deck),n=len(w),pts=w))
    out.sort(key=lambda x:-x['n']);return out
def necks(q):
    """Things that touch at a corner or a narrow place are cut there: the ground plan is eaten away until it falls into pieces."""
    lo=q[:,:2].min(0);i=np.floor((q[:,:2]-lo)/FINE).astype(int)+2;m=np.zeros(i.max(0)+3,bool);m[tuple(i.T)]=True
    if np.ptp(q[:,:2],axis=0).max()<.40:return[q]
    m=nd.binary_closing(m,np.ones((3,3)))
    for k in range(1,5):
        L,n=nd.label(nd.binary_erosion(m,iterations=k));big=[a for a in range(1,n+1)if(L==a).sum()>=4]
        if len(big)>1:
            D=np.stack([nd.distance_transform_edt(L!=a)for a in big]);w=D[:,i[:,0],i[:,1]].argmin(0);return[q[w==a]for a in range(len(big))]
    return[q]
def parts(q,deck):
    """Things that touch each other: a long group is cut where its height changes by 5 cm or more."""
    e=np.ptp(q[:,:2],axis=0);a=int(e.argmax())
    if e[a]<.40:return[q]
    b=np.floor((q[:,a]-q[:,a].min())/.03).astype(int);H=np.array([np.quantile(q[b==k,2],.97)-deck if(b==k).sum()>=3 else np.nan for k in range(b.max()+1)]);cuts=[0];ref=None
    for k in range(len(H)):
        if not np.isfinite(H[k]):continue
        w=H[k:k+3];w=w[np.isfinite(w)];now=float(np.median(w))
        if ref is None:ref=now;continue
        if abs(now-ref)>.05 and k-cuts[-1]>=3 and len(H)-k>=3:cuts.append(k);ref=now
    if len(cuts)==1:return[q]
    cuts.append(len(H));return[q[(b>=x)&(b<y)]for x,y in zip(cuts,cuts[1:])]
def likely(x,noun):
    """How well the measured size fits: 0 good, down to about -8. Too small is a mild fault, a side may be hidden."""
    s=0.
    for d,(m,q)in zip(sorted(x['size'],reverse=True),SIZE[noun][:2]):z=(d-m)/q;s+=min(z*z/2,3.)*(1. if z>0 else .35)
    m,q=SIZE[noun][2];z=(x['h']-m)/q;return-s-min(z*z/2,5.)
def share(x,noun,a):
    """Size and the model's lettered answer together, set against every other name that the thing could have. 4.2 is a clear yes, below 1 is doubtful."""
    w=dict(zip(THINGS,a));c={k:1.5*w[k]+(likely(x,k)if k in MACHINES else-2.)for k in THINGS};n=THING.get(noun,noun);v=np.array(list(c.values()));m=v.max();return float(4.2+c[n]-m-np.log(np.exp(v-m).sum())+.3*max(c[n],-12.))
def shown(v,M,x,pad=.02):
    """Pixels of one picture that lie on a thing given by its extents, as a box, and their number."""
    P=v.setdefault('_p',cloud(v));q=v.setdefault('_m',np.c_[M.to(P[...,:2].reshape(-1,2)),P[...,2].reshape(-1)].reshape(P.shape));m=((q>x['lo']-pad)&(q<x['hi']+pad)).all(-1);j,i=np.nonzero(m)
    return(0,None)if len(i)<20 else(len(i),[float(np.quantile(i,.01)),float(np.quantile(j,.01)),float(np.quantile(i,.99)),float(np.quantile(j,.99))])
# ---------- from a box in a picture to a place on the floor ----------
AX=[np.array(a,float)for a in((1,0),(-1,0),(0,1),(0,-1))]
def lift(M,v,box,kind):
    """Points of the thing inside its box: the largest depth layer, then its extents in the map frame."""
    H,W=v['depth'].shape;x0,y0,x1,y1=box;x0,x1=np.clip((x0,x1),0,W-1);y0,y1=np.clip((y0,y1),0,H-1)
    if x1-x0<4 or y1-y0<4:return None
    P=v.setdefault('_p',cloud(v));N=v.setdefault('_n',normals(P));d=np.asarray(v['depth'],float)
    mx,my=.12*(x1-x0),.12*(y1-y0);core=(slice(int(y0+my),int(np.ceil(y1-my))+1),slice(int(x0+mx),int(np.ceil(x1-mx))+1))
    c=P[core].reshape(-1,3);k=np.isfinite(c).all(1)&(c[:,2]>.05)
    if k.sum()<12:return None
    c=c[k];z=np.median(c[:,2]);m=np.median(np.c_[M.to(c[:,:2])],0);full=P[int(y0):int(y1)+1,int(x0):int(x1)+1].reshape(-1,3);n=N[int(y0):int(y1)+1,int(x0):int(x1)+1].reshape(-1,3)
    k=np.isfinite(full).all(1)&(full[:,2]>.05);full,n=full[k],n[k];q=np.c_[M.to(full[:,:2]),full[:,2]];r=np.linalg.norm(q[:,:2]-m,axis=1);k=r<max(.45,kind['w'][1]*.75);q=q[k];n=n[k]
    if len(q)<12:return None
    cut=[x0<=2,x1>=W-3,y0<=2,y1>=H-3]
    # Horizontal normals vote for the side that is seen.
    h=np.isfinite(n).all(1)&(abs(n[:,2])<.3);u=n[h,:2]@M.R;vote=[float((u@a>.9).mean())if len(u)else 0. for a in AX]
    # Sight lines through the middle and the two sides of the box, for the place along a flat front.
    K,T=v['K'],v['T'];cy=(y0+y1)/2;ray=[(np.array([(x-K[0,2])/K[0,0],(cy-K[1,2])/K[1,1],1.])@T[:3,:3].T)[:2]@M.R for x in(x0,(x0+x1)/2,x1)]
    d=np.linalg.norm(np.c_[full[:,:2]-T[:2,3]],axis=1);dc=np.median(np.linalg.norm(c[:,:2]-T[:2,3],axis=1));near=(d<dc+.10)&(d>dc-.25)&(full[:,2]>.5)      # the thing without the wall behind it
    top=float(np.quantile(full[near,2],.98))if near.sum()>8 else None
    lo,hi=np.quantile(q,[.04,.96],axis=0);return dict(top=top,eye=M.to(T[:2,3]),ray=ray,nq=(n[:,:2]@M.R),q=q,mid=(lo+hi)/2,lo=lo,hi=hi,cut=cut,vote=vote,seen=len(q),core=m,z=float(z))
def ends(c,a):
    """The two ends of the thing along the wall for a front that faces AX[a], as (place, cut by the picture edge), and the depth of that front.
    Sight lines through the box sides cut with the flat front, narrowed to where that front was really measured (a visible side face is not front). None when no flat front is seen."""
    ax=AX[a];t=np.array([-ax[1],ax[0]]);k=c['nq']@ax>.9
    if k.mean()<.15 or k.sum()<12:return None
    d=c['q'][k,:2]@ax;h=np.histogram(d,np.arange(-8,8,.04));n1=float(np.median(d[abs(d-h[1][h[0].argmax()]-.02)<.04]));s=[]
    for r in(c['ray'][0],c['ray'][2]):
        f=r@ax
        if f>-.15*np.linalg.norm(r):return None
        s.append(float((c['eye']+r*(n1-c['eye']@ax)/f)@t))
    e=c['q'][k,:2][abs(d-n1)<.05]@t;x0,x1=np.quantile(e,[.01,.99]);out=[(s[0],c['cut'][0]),(s[1],c['cut'][1])];out.sort(key=lambda x:x[0])
    lo,hi=max(out[0][0],x0),min(out[1][0],x1)
    return None if hi-lo<.04 else((float(lo),out[0][1]),(float(hi),out[1][1]),n1)
def along(c,a):
    """Place, width and depth of the thing for a front that faces AX[a]."""
    if c.get('place')and c['place'][0]==a:return c['place'][1:]
    e=ends(c,a)
    if e:return(e[0][0]+e[1][0])/2,e[1][0]-e[0][0],e[2]
    ax=AX[a];t=np.array([-ax[1],ax[0]]);s=c['q'][:,:2]@t;return float(c['core']@t),float(np.subtract(*np.quantile(s,[.97,.03]))),float(np.quantile(c['q'][:,:2]@ax,.97))
def front(M,c,edge,ban=()):
    """Which way the thing faces, and the base pose square in front of it. The floor nearest to it lies before its front; seen faces break ties."""
    C=M.cloud();best=[]
    for a,ax in enumerate(AX):
        if a in ban:continue
        t=np.array([-ax[1],ax[0]]);s0,w0,n0=along(c,a)
        s,n=C[:,:2]@t,C[:,:2]@ax;k=(abs(s-s0)<.12)&(n>n0-.75)&(n<n0+1.6);s,n,z=s[k],n[k],C[k,2]
        solid=(z>.25)&(z<1.10);fl=z<.03
        if solid.sum()<15:continue
        # Walk outward from the thing until solid ends and floor or nothing begins.
        b=np.arange(n0-.6,n0+1.6,.02);hs=np.histogram(n[solid],b)[0]>=2;hf=np.histogram(n[fl],b)[0]>=1;i0=int(np.clip((n0-(n0-.6))/.02,0,len(hs)-1))
        near=np.nonzero(hs[:i0+4])[0]
        e=near[-1]if len(near)else None;j=i0 if e is None else e
        while True:                                  # gaps under 12 cm belong to the same block (toe kicks, handles)
            w=np.nonzero(hs[j+1:j+7])[0]
            if not len(w):break
            j=j+1+w[-1]
        # Seen floor is the better sign of where the front ends: a deep basin hides part of its own counter and looks like a gap.
        g=np.nonzero(hf[max(0,i0-3):]&~hs[max(0,i0-3):])[0]+max(0,i0-3);g=[x for x in g if x+3<len(hf)and hf[x:x+4].sum()>=3]
        if g and g[0]*.02<1.7:
            w=np.nonzero(hs[:g[0]+3])[0]
            if len(w)and w[-1]>=j:j=w[-1];e=j
        if e is None and j==i0:continue
        band=(n>b[j]-.10)&(n<b[j]+.03)&solid;lim=b[j]+.02
        level=(z>.80)&(z<1.06)&(n<lim+.01)&(n>lim-.12);eg=float(np.quantile(n[level],.985))if level.sum()>=12 else float(np.quantile(n[band],.95))if band.sum()>=6 else lim
        floor=float(hf[j+1:j+40].mean())if j+1<len(hf)else 0.;gap=eg-min(n0,float(c['core']@ax));wall=((z>1.25)&(n>eg-.10)&(n<eg+.45)).sum()>=15 and floor<.1     # a wall, not merely floor that is hidden
        # A front that goes on above the counter leaves no room for the arm: stand farther away.
        s2,n2=C[:,:2]@t-s0,C[:,:2]@ax;up=(abs(s2)<.30)&(C[:,2]>1.15)&(C[:,2]<1.6)&(n2>eg-.12)&(n2<eg+.06);tall=bool((np.histogram(s2[up],np.linspace(-.3,.3,11))[0]>=2).sum()>=7)     # a broad face, not a single thing on the counter
        wall|=tall and floor<.1;st=edge+(TALL if tall else 0.)
        pose=np.r_[ax*(eg+st)+t*s0,np.arctan2(-ax[1],-ax[0])];fit=M.fits(*pose,slack=.13)
        # Depth behind the edge, seen face, floor in front, room for the base.
        best.append((max(0.,gap)*3.-1.2*c['vote'][a]-(.8*floor if floor>.1 else .4)+(0. if fit else 1.5)+(2. if wall else 0.),a,pose,dict(gap=round(gap,3),vote=round(c['vote'][a],2),floor=round(floor,2),fit=bool(fit),tall=bool(tall),edge=round(eg,3))))
    if not best:return None
    best.sort(key=lambda x:x[0]);return dict(pose=best[0][2],axis=best[0][1],score=best[0][0],notes=[(b[1],round(b[0],2),b[3])for b in best])
def shape(c,ax,kind,M):
    """How well size and height fit the noun: 0 good, larger worse. A side cut by the picture edge can only be too small."""
    t=np.array([-AX[ax][1],AX[ax][0]]);s0,w,n1=along(c,ax);bad=0.;edge=c['cut'][0]or c['cut'][1]
    lo,hi=kind['w'];bad+=max(0.,lo-w)/lo*(0. if edge else 1.)+max(0.,w-hi)/hi
    if kind.get('h')and c['top']is not None and not c['cut'][2]:
        C=M.cloud();n=np.linalg.norm(C[:,:2]-c['core'],axis=1);k=(n<.45)&(C[:,2]>.82)&(C[:,2]<1.02);base=float(np.median(C[k,2]))if k.sum()>20 else .92
        c['tall']=round(c['top']-base,3);h0,h1=kind['h'];bad+=min(1.2,max(0.,h0-c['tall'],c['tall']-h1)/.06)
    z=float(c['z']);bad+=kind.get('off',2.)*max(0.,kind['z'][0]-z,z-kind['z'][1])
    if kind.get('tall'):       # solid front above counter height within the width
        C=M.cloud();n=C[:,:2]@AX[ax];k=(abs(C[:,:2]@t-s0)<.25)&(abs(n-n1)<.15);bad+=0. if (k&(C[:,2]>1.25)&(C[:,2]<1.7)).sum()>=20 else .8*kind['tall']
    return round(bad,3),round(w,3)
# ---------- the run ----------
SURE=.6                          # below this value the room is looked at again from another place
CALLS=90;SCAN=64                 # questions to the small model per run (every name counts), and how many of them the scans may use
GOOD=1.5                         # a near look below this value is not taken as the thing: the next place is tried
class Run:
    def __init__(self,text,v,send,grab,budget,judge,noun=None,closed=False):
        self.text=text;self.noun=noun or parse(text);self.closed=float(closed);self.kind=KIND[self.noun];self.ask=self.kind.get('via',self.noun);self.look=KIND[self.ask]
        self.send,self.raw,self.budget,self.judge=send,grab,budget,judge;self.n=0;self.k=0;self.calls=0;self.log=[];self.cands=[];self.barred=[];self.tried=[];self.later=[];self.shots=[];self.geo=[];self.noway=[];self.told=[];self.v=v
        self.s={k:np.asarray(v[k])for k in('base','quat')};self.yaw0=yawof(v['quat']);self.M=Map(v['base'][:2],self.yaw0);self.speed=[];self.spin=[]
        self.edge=self.start_edge(v);self.stand=float(np.clip(self.edge+.03,.17,.19))         # the start stance, kept off the front so that the bumper does not rub
        self.report=dict(text=text,noun=self.noun,ask=self.ask,edge=round(self.edge,3),log=self.log,steps=[])
    def pose(self):q=self.M.to(self.s['base'][:2]);return np.r_[q,wrap(yawof(self.s['quat'])-self.yaw0)]
    def start_edge(self,v):
        p=cloud(v);u=normals(p)[...,2].reshape(-1);p=p.reshape(-1,3);k=np.isfinite(p).all(1)&np.isfinite(u)&(u>.97);p=p[k];q=self.M.to(p[:,:2]);k=(abs(p[:,2]-.93)<.10)&(abs(q[:,1])<.65)&(q[:,0]>.0)&(q[:,0]<.6)
        return float(np.clip(np.quantile(q[k,0],.01),.13,.24))if k.sum()>150 else EDGE
    def tick(self,vx,vy,w,stage):
        if self.n>=self.budget:raise Over('budget')
        done,s=self.send({'action.end_effector_position':np.zeros(3),'action.end_effector_rotation':np.zeros(3),'action.gripper_close':np.full(1,self.closed),'action.control_mode':np.ones(1),
            'action.base_motion':np.clip(np.array([vx,vy,w,0.],float),-1,1)},stage);self.n+=1;self.s={k:np.asarray(s[k])for k in self.s}
        if done:raise Done('native end')
    def halt(self,n=3):
        for _ in range(n):self.tick(0,0,0,'stand')
    # looking costs no step
    def views(self,tag):
        out=[]
        for c in('left','right'):
            v=self.v if self.k==0 and c=='left'and self.n==0 else self.raw('n%d_%s_%s'%(self.k,tag,c),camera=c)
            if v is self.v:v=dict(v)
            v['cam']=c;v['name']='%d_%s_%s'%(self.k,tag,c);self.M.add(v);out.append(v);self.shots.append(v)
        self.k+=1;return out
    def query(self,img,names,mode):self.calls+=len(names);return self.judge(img,names,mode)
    def picture(self,v,size=448):
        from PIL import Image
        return Image.fromarray(v['rgb']).resize((size,size),Image.Resampling.BICUBIC)
    def detect(self,v,tag,least=-1.,known=None):
        """Ask whether the thing is in the picture, where, and whether the cut-out shows it. Lift the answer to the floor plan."""
        if self.calls>=(CALLS if tag=='near'else SCAN):self.report['cap']=self.report.get('cap',0)+1;return None
        im=self.picture(v);a=self.query(im,[self.ask],'there')[0]if known is None else known;r=dict(view=tag+'_'+v['cam'],there=round(a,2),at=self.M.to(v['base'][:2]).round(3).tolist()+[round(float(wrap(yawof(v['quat'])-self.yaw0)),3)]);self.report['steps'].append(r)
        if a<least:
            if tag!='near':self.later.append((a,v,tag))
            return None
        b=self.query(im,[self.ask],'box')[0]
        if b is None:return None
        f=v['rgb'].shape[1]/im.width;b=[x*f for x in b];r['box']=[round(x,1)for x in b];c=lift(self.M,v,b,self.look)
        if c is None:r['lift']='too few points';return None
        F=self.face(c)
        if F is None:r['front']='none';return None
        bad,w=shape(c,F['axis'],self.look,self.M)
        if self.ask in('stove','stovetop','cooktop')and any(np.linalg.norm(b['mid']-c['mid'][:2])<.45 for b in basins(self.M)if b['around']>=3 and b['n']>=100):bad+=.6          # a sink is the usual mistake
        home=np.linalg.norm(F['pose'][:2])<.55 and abs(wrap(F['pose'][2]))<.3     # the thing the robot already stands at is not a place to go to
        full=0. if c['cut'][0]or c['cut'][1]else .4
        # The cut-out with some surroundings. Other nouns that the measured height also allows are asked too; only the difference counts.
        x0,y0,x1,y1=b;s=max(72.,2.2*max(x1-x0,y1-y0))/2;cx,cy=(x0+x1)/2,(y0+y1)/2;other=[]
        from PIL import Image
        cr=Image.fromarray(v['rgb']).crop(tuple(int(round(q))for q in(cx-s,cy-s,cx+s,cy+s))).resize((336,336),Image.Resampling.BICUBIC)
        if a>0 and bad<.7:other=self.rivals(c)
        ms=self.query(cr,[self.ask]+other,'middle');m=ms[0];diff=m-max(ms[1:])if other else 0.
        c.update(there=a,middle=m,bad=bad,width=w,front=F,view=r['view'],score=.5*min(a,4)+.5*min(m,4)+float(np.clip(diff,-1.5,1.5))-2.5*bad+full-(3. if home else 0.),whole=not(c['cut'][0]or c['cut'][1]),k=self.k)
        r.update(middle=round(m,2),rivals=dict(zip(other,np.round(ms[1:],2).tolist())),mid=c['mid'].round(3).tolist(),width=w,height=c.get('tall'),bad=bad,cut=[bool(q)for q in c['cut']],dock=F['pose'].round(3).tolist(),front=F['notes'],score=round(c['score'],2),home=bool(home));self.cands.append(c);return c
    # ----- things found by shape first, named afterwards
    def face(self,c):
        """The front of a find, without the sides that turned out to have no way to them."""
        ban=[a for m,a in self.noway if np.linalg.norm(m-c['mid'][:2])<.3];return front(self.M,c,self.stand,ban)or(front(self.M,c,self.stand)if ban else None)
    def other(self,c):
        """No way to this front: the next likely side of the same thing that can be reached. Returns the plan."""
        old=c['front'];n=len(self.noway)
        for _ in range(3):
            self.noway.append((c['mid'][:2].copy(),c['front']['axis']));F=front(self.M,c,self.stand,[a for m,a in self.noway if np.linalg.norm(m-c['mid'][:2])<.3])
            if F is None or F['score']>max(0.,old['score'])+3.:break
            c['front']=F;T=path(self.M,self.pose(),F['pose'])
            if T is not None:self.log.append(dict(stage='other side',at=c['mid'].round(2).tolist(),dock=F['pose'].round(3).tolist(),score=round(F['score'],2)));return T
        c['front']=old;del self.noway[n:];return None
    def whole(self,x,score,there,middle,**kw):
        """A find in the form that front() and best() use, made from its extents in the map."""
        lo,hi=x['lo'],x['hi'];g=np.stack(np.meshgrid(np.linspace(lo[0],hi[0],7),np.linspace(lo[1],hi[1],7)),-1).reshape(-1,2);z=float((lo[2]+hi[2])/2);q=np.c_[g,np.full(len(g),z)];m=(lo[:2]+hi[:2])/2
        c=dict(top=None,eye=np.zeros(2),ray=[np.ones(2)]*3,nq=np.zeros((len(q),2)),q=q,mid=np.r_[m,z],lo=np.r_[lo[:2],z],hi=np.r_[hi[:2],z],cut=[False]*4,vote=[0.]*4,seen=x['n'],core=m,z=z,there=there,middle=middle,bad=0.,width=float(max(hi[:2]-lo[:2])),view='shape',whole=True,k=self.k,geo=x)
        F=self.face(c)
        if F is None:return None
        c['front']=F;home=np.linalg.norm(F['pose'][:2])<.55 and abs(wrap(F['pose'][2]))<.3;c['score']=score-(3. if home else 0.)
        self.report['steps'].append(dict(view='shape%d'%self.k,there=round(there,2),middle=round(middle,2),rivals=kw,mid=c['mid'].round(3).tolist(),width=round(c['width'],2),height=round(x.get('h',0.),3),bad=0.,cut=[False]*4,dock=F['pose'].round(3).tolist(),front=F['notes'][:1],score=round(c['score'],2),home=bool(home),n=x['n']));return c
    def crop(self,x,wide,least):
        """The picture that shows the most of a thing, cut to it."""
        best=None
        for v in self.shots:
            n,b=shown(v,self.M,x)
            if b is None:continue
            W=v['rgb'].shape[1];w=n*(.5 if b[0]<2 or b[1]<2 or b[2]>W-3 or b[3]>W-3 else 1.)
            if best is None or w>best[0]:best=(w,n,b,v)
        if best is None:return None
        from PIL import Image
        _,n,b,v=best;s=max(least,wide*max(b[2]-b[0],b[3]-b[1]))/2;cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        return n,Image.fromarray(v['rgb']).crop(tuple(int(round(q))for q in(cx-s,cy-s,cx+s,cy+s))).resize((336,336),Image.Resampling.BICUBIC)
    def tell(self,x,cost,names,mode,wide,least):
        """The model's answer for one thing. It is asked again only when a much larger picture of it has come in."""
        r=self.crop(x,wide,least)
        if r is None:return None
        n,im=r;old=[o for o in self.told if np.linalg.norm(o[0]-x['mid'])<.12]
        if old and n<1.8*old[-1][1]:return old[-1][2]
        if self.calls+cost>CALLS:self.report['cap']=self.report.get('cap',0)+1;return old[-1][2]if old else None
        self.calls+=cost-len(names);a=self.query(im,names,mode);self.told.append((x['mid'].copy(),n,a));return a
    def shapes(self):
        """All places in the map whose shape and size fit the noun, with a value on the scale of best()."""
        if self.noun not in SHAPED:return
        out=[]
        if self.noun in('shelves','shelf'):
            B=boards(self.M)[:6];B+=[b for b in edges(self.M,self.pose()[:2])if not any((abs(b['mid']-x['mid'])<(b['size']+x['size'])/2).all()for x in B)]
            for b in B:
                e=b['size'];x=dict(b,lo=np.r_[b['mid']-e/2,b['z']],hi=np.r_[b['mid']+e/2,b['z']+.03]);s=3.9-min(4.,max(0.,abs(e.min()-.39)-.02)/.035)-max(0.,abs(b['z']-1.41)-.035)/.03-(1. if e.max()<.5 else 0.)-(.8 if b['n']<100 else 0.)-(1.2 if b.get('edge')else 0.)          # boards seen in development kitchens: .38 to .40 m deep, 1.39 to 1.42 m high
                out.append(self.whole(x,s,0.,0.))
        elif self.noun=='sink':
            for b in basins(self.M)[:4]:
                e=b['size']
                if b['around']<3 or b['n']<25:continue
                x=dict(b,lo=np.r_[b['mid']-e/2,.62],hi=np.r_[b['mid']+e/2,.94]);a=self.tell(x,1,['sink'],'middle',1.8,72.)
                if a:out.append(self.whole(x,.3+.7*float(np.clip(a[0],-4,4))+.7*min(1.,b['n']/300),0.,a[0]))
        else:
            L=[(likely(x,self.noun),x)for x in machines(self.M)if x['size'].min()>.03];L=sorted([(p,x)for p,x in L if p>-5.],key=lambda q:-q[0])[:9]
            for p,x in L:
                a=self.tell(x,2,THINGS,'which',1.5,48.)
                if a:w=dict(zip(THINGS,a))[THING.get(self.noun,self.noun)];out.append(self.whole(x,share(x,self.noun,a),p,w,top=THINGS[int(np.argmax(a))]))
        self.geo=[c for c in out if c is not None]
    def again(self,c):
        """The same thing measured again on the map as it is now."""
        self.shapes();L=[x for x in self.geo if np.linalg.norm(x['mid'][:2]-c['mid'][:2])<.30 and x['front']['axis']==c['front']['axis']];return min(L,key=lambda x:np.linalg.norm(x['mid'][:2]-c['mid'][:2]))if L else None
    def rivals(self,c):
        if self.look.get('h'):
            h=c.get('tall');return[n for n in SMALL if n!=self.ask and(h is None or KIND[n]['h'][0]-.02<=h<=KIND[n]['h'][1]+.02)][:3]
        return[]                     # for large units the shape decides; 'cabinet' beats the right noun too often (probe cp543np2)
    def best(self):
        """Groups the finds by place. A place found in several pictures counts more."""
        C=self.cands+self.geo
        if not C:return None
        for c in C:                       # fronts are read again on the map as it is now
            F=None if c.get('near')or'geo'in c else self.face(c)
            if F:c['front']=F
            c['raw']=c.get('raw',c['score']);c['score']=c['raw']-.8*float(np.clip(c['front']['score'],0,3))
        g=[]
        for c in sorted(C,key=lambda c:-c['score']):
            for h in g:
                if np.linalg.norm(h[0]['mid'][:2]-c['mid'][:2])<(.18 if'geo'in c else .55):h.append(c);break
            else:g.append([c])
        def val(h):return h[0]['score']+(.8 if len(h)>1 and h[1]['score']>0 and'geo'not in h[0]else 0.)
        g=[h for h in g if not any(np.linalg.norm(h[0]['mid'][:2]-x)<(.18 if'geo'in h[0]else .4)for x in self.barred+self.tried)]
        if not g:return None
        g.sort(key=lambda h:-val(h));h=g[0];lead=val(h)-(val(g[1])if len(g)>1 else -9.)
        # Refresh the front with everything mapped since, from the newest whole view of this place.
        w=[c for c in h if c['whole']and c['score']>h[0]['score']-1.5]or h;c=max(w,key=lambda c:(c['k'],c['score'])if c.get('near')else(-1,c['score']))
        F=self.face(c)
        if F:c['front']=F
        return dict(c=c,value=val(h),lead=lead,places=len(g))
    # ---------- motion ----------
    def turn(self,delta,stage,more=False,shift=None,clear=False):
        """Turn by delta. shift is a place (map frame) for the middle of the base to reach on the way. more: do not slow down at the end, turning goes on.
        A turn that is held up slides away from the nearest things and tries again. Returns the angle really turned."""
        gone=0.;last=self.pose();still=0;slides=0;hung=0
        while abs(delta-gone)>.03:
            e=delta-gone;p=self.pose();v=np.zeros(2);w=np.sign(e)*np.clip(abs(e)*(9. if more else 2.5),.18,1.)
            if shift is not None:
                d=(shift-self.hub(p))@rot(p[2]);L=np.linalg.norm(d)
                if L<.03 or hung>=4:shift=None
                else:
                    v=d/L*np.clip(.235+10.*L,.28,1.)
                    if L>(.12 if clear else .18):w*=0. if clear else .35     # first clear of the front, then the full turn
            self.tick(v[0],v[1],w,stage);q=self.pose();da=wrap(q[2]-last[2]);m=np.linalg.norm(self.hub(q)-self.hub(last));last=q;gone+=da
            if shift is None and abs(w)>.95:self.spin.append(abs(da))
            hung=hung+1 if shift is not None and m<.0015 else 0;still=still+1 if abs(da)<.0015 and m<.0015 else 0
            if still>7:
                slides+=1;still=0
                if slides>3:self.log.append(dict(stage=stage,result='held up',turned=round(gone,2)));break
                shift=self.hub(q)+self.roomier(q);clear=False
        return gone
    def hub(self,p):return p[:2]+PIVOT*np.array([np.cos(p[2]),np.sin(p[2])])
    def roomier(self,p,reach=.45):
        """The place nearby with most room to turn. Seen floor counts, cells not seen count half."""
        self.M.dist();n=int(reach/CELL);i=self.M.ij(p[:2]+PIVOT*np.array([np.cos(p[2]),np.sin(p[2])]));k=slice(i[0]-n,i[0]+n+1),slice(i[1]-n,i[1]+n+1);known=(self.M.floor>0)[k];r=np.minimum(self.M.dl[k],.60)*np.where(known,1.,.7);a,b=np.indices(r.shape)-n
        r=r-.25*np.hypot(a,b)*CELL;x,y=np.unravel_index(r.argmax(),r.shape);self.log.append(dict(stage='room',move=[round(float((x-n)*CELL),2),round(float((y-n)*CELL),2)]));return np.array([x-n,y-n])*CELL
    def side(self,vs):
        """Turn first toward the side with more open space."""
        r=[]
        for s in(1,-1):
            d=[]
            for v in vs:p=v.setdefault('_p',cloud(v)).reshape(-1,3);p=p[np.isfinite(p).all(1)];q=self.M.to(p[:,:2])-self.pose()[:2];d.append(q[q[:,1]*s>.5])
            d=np.concatenate(d);r.append(float(np.quantile(np.linalg.norm(d,axis=1),.95))if len(d)>50 else 0.)
        q=self.M.cloud();p=self.pose();l=(q[:,:2]-p[:2])@rot(p[2]);k=(q[:,2]>.06)&(q[:,2]<1.1)&(l[:,0]>-.75)&(l[:,0]<.20)      # solid things beside the base
        self.beside=[float(np.quantile(x,.02))if len(x)>25 else 2. for x in(l[k&(l[:,1]>.27),1],-l[k&(l[:,1]<-.27),1])];self.report['open']=[round(x,2)for x in r+self.beside];a,b=self.beside
        return(1. if a>b else -1.)if min(a,b)<.75 and abs(a-b)>.12 else 1. if r[0]>=r[1]else -1.
    def scan(self,back=False):
        """Turn round and look. It ends early at a clear find. back: first away from the front the robot stands at."""
        vs=self.views('start');sg=self.side(vs);again=self.n>0
        STEP,total=1.15,2*np.pi-1.35;gone=0.;p=self.pose();flip=False
        a,b=self.beside;aside=max(0.,ROOM-b)-max(0.,ROOM-a);aside=float(np.clip(aside,-.4,.4))        # away from a run of cabinets close to one side
        shift=(self.hub(p)-.25*np.array([np.cos(p[2]),np.sin(p[2])])if back else None)if again else self.hub(p)+np.array([-max(.08,SWING-self.edge),aside])        # room for the tail beside the counter
        clear=abs(aside)>.05
        first=vs                                              # the first pictures are read after the first turn, so motion starts at once
        while True:
            b=self.best()if first is None else None
            if b and b['value']>(3.3 if self.noun in SHAPED[3:]else 2.2)and b['lead']>1. and b['c']['whole']and b['c']['bad']<.35:break
            if gone>=total-.05:break
            d=min(STEP,total-gone);x=abs(self.turn(sg*d,'scan',more=True,shift=shift,clear=clear));shift=None;clear=False;gone+=x
            if x<.3:
                if flip:break
                flip=True;self.turn(-sg*gone,'scan back',more=True);sg=-sg;gone=0.;continue      # held up on this side: back, and round the other way
            now=self.views('scan')
            if self.noun in SHAPED:first=None;self.shapes();continue
            for v in(first or[]):self.detect(v,'start')
            first=None
            for v in now:self.detect(v,'scan')
        self.report['scanned']=round(gone,2);self.full=gone>=total-.05 or flip;b=self.best()
        if b is None or b['value']<SURE:           # nothing convincing: the pictures with the least bad answers are searched too
            for a,v,tag in sorted(self.later,key=lambda x:-x[0])[:4]:self.detect(v,tag+'_again',-99.,a)
            self.later=[];b=self.best()
        return b
    def go(self,P,stage,look=True,tol=.02):
        """Follow a pose list. The farthest listed pose that can be reached by a straight blended move is the target of each step."""
        P=np.array(P,float);P[:,2]=np.unwrap(P[:,2]);i=0;still=0;since=0.;last=self.pose();t=0
        while True:
            p=self.pose();a=P[-1,2]+wrap(p[2]-P[-1,2]);e=P[-1]-np.r_[p[:2],a]
            if np.linalg.norm(e[:2])<tol and abs(e[2])<.03:break
            if t%4==0:
                i=max(i,int(np.argmin(np.linalg.norm(P[:,:2]-p[:2],axis=1)+.3*abs(wrap(P[:,2]-p[2])))));j=i
                for q in range(len(P)-1,i,-1):
                    da=wrap(P[q,2]-p[2]);f=np.linspace(0,1,max(3,int(np.linalg.norm(P[q,:2]-p[:2])/.05)+2,int(abs(da)/.15)+2))[1:-1]
                    if q<=i+1 or all(self.M.fits(*(p[:2]+(P[q,:2]-p[:2])*s),p[2]+da*s)for s in f):j=q;break
                j=max(j,min(i+1,len(P)-1))
            g=P[j];end=j==len(P)-1;d=(g[:2]-p[:2])@rot(p[2]);L=np.linalg.norm(d);w=wrap(g[2]-p[2]);v=d/max(L,1e-6)*(np.clip(.235+10.*L,.28,1.)if end or L<.12 else 1.)if L>.012 else np.zeros(2)
            if L>.3 and abs(w)>.05:w=np.sign(w)*max(abs(w)*2.5,.25);w=np.clip(w,-1,1)
            else:w=np.sign(w)*np.clip(abs(w)*2.5,.18,1.)if abs(w)>.02 else 0.
            u=np.array([v[0],v[1]+PIVOT*w*W_STEP/V_STEP]);u/=max(1.,np.linalg.norm(u));self.tick(u[0],u[1],w,stage);t+=1;q=self.pose();m=float(np.linalg.norm(q[:2]-last[:2]));self.speed.append((float(np.linalg.norm(u)),m));since+=m
            still=still+1 if m<.0015 and abs(wrap(q[2]-last[2]))<.002 else 0;last=q
            if still>12:self.log.append(dict(stage=stage,at=q.round(3).tolist(),target=g.round(3).tolist(),steps=t,result='held up'));self.M.block(q[:2]+rot(q[2])@(v/max(1e-6,np.linalg.norm(v))*.42));return False
            if look and since>.7:return None                      # time to look again
            if t>330:return False
        self.log.append(dict(stage=stage,steps=t,at=self.pose().round(3).tolist(),want=P[-1].round(3).tolist(),result='ok'));return True
    def pick(self,b):
        """The best find that can be reached with the steps that are left. One clearly better than the rest is kept even when only a place near its front is free."""
        kept=None;self.barred=[]
        while b is not None:
            goal=b['c']['front']['pose'];T=path(self.M,self.pose(),goal)
            if T is None:
                r=self.approach(goal)
                if r is not None:T=path(self.M,self.pose(),r)
                if T is None:T=self.other(b['c'])
            if T is not None and T['steps']<min(400.,2.*(self.budget-self.n)):return b if kept is None or b['value']>kept['value']-1. else kept
            self.log.append(dict(stage='choice',barred=b['c']['view'],value=round(b['value'],2),cost=None if T is None else round(T['steps'],1)));kept=kept or b;self.barred.append(b['c']['mid'][:2].copy());b=self.best()
        return kept
    def elsewhere(self):
        """The open place on seen floor, at least a metre away, from which most of the room should be visible."""
        self.M.dist();p=self.pose();i,j=np.nonzero((self.M.floor>0)&(self.M.dl>.62))
        if not len(i):return None
        q=np.c_[i+.5,j+.5]*CELL-self.M.half;d=np.linalg.norm(q-p[:2],axis=1);v=np.minimum(self.M.dl[i,j],1.2)+.35*np.minimum(d,2.5);v[d<1.]=-9
        for k in np.argsort(-v)[:200:20]:
            if v[k]<0:break
            T=path(self.M,p,np.r_[q[k],p[2]])
            if T is not None and T['steps']<.4*(self.budget-self.n):return T
        return None
    def drive(self,b):
        """Plan, drive a stretch, look, correct, dock."""
        fails=trims=looks=0;c=b['c'];self.report['chosen']=dict(view=c['view'],value=round(b['value'],2),lead=round(b['lead'],2),places=b['places'],dock=c['front']['pose'].round(3).tolist())
        while True:
            goal=c['front']['pose'];p=self.pose();T=path(self.M,p,goal)
            if T is None:
                r=self.approach(goal);self.log.append(dict(stage='plan',result='no way',instead=None if r is None else r.round(3).tolist()))
                if r is None and fails<=2 and self.other(c)is not None:fails+=1;continue
                if r is None or fails>2:raise Stop('no way to the front')
                fails+=1;T=path(self.M,p,r)
                if T is None:raise Stop('no way near the front')
            self.log.append(dict(stage='plan',from_=p.round(3).tolist(),to=T['poses'][-1].round(3).tolist(),cost=round(T['steps'],1),poses=len(T['poses'])))
            o=self.go(T['poses'],'drive')
            p=self.pose()
            if o is False and np.linalg.norm(T['poses'][-1][:2]-p[:2])<.09 and abs(wrap(T['poses'][-1][2]-p[2]))<.08:o=True     # touching the front at the goal
            if o is False:
                fails+=1
                if fails>4:raise Stop('held up')
                q=p[:2]+self.roomier(p);self.go(np.array([p,np.r_[q,p[2]]]),'make room',look=False,tol=.04)
                continue
            vs=self.views('way');p=self.pose();d=np.linalg.norm(goal[:2]-p[:2]);n=self.closer(c,vs,goal)if d<2.0 and looks<4 and abs(wrap(goal[2]-p[2]))<.6 and not c.get('near',0)>=(2 if o is True else 1)else None
            if n is not None:c=n
            if d<2.0 and abs(wrap(goal[2]-p[2]))<.6:looks+=1
            F=self.face(c)
            if F and F['axis']==c['front']['axis']and np.linalg.norm(F['pose'][:2]-goal[:2])<.6:c['front']=F
            if o is True:
                if np.linalg.norm(c['front']['pose'][:2]-p[:2])>.05 and trims<4:trims+=1;continue
                return c
    def check(self,c):
        """What the pictures from the stopping place say about the thing in front. Large numbers mean yes."""
        if'geo'in c:self.views('dock');x=self.again(c);return-9. if x is None else x['score']
        if c.get('near')==2:return c['score']
        p=self.pose();L=[x for x in(self.detect(v,'near')for v in self.views('dock'))if x is not None and np.linalg.norm(x['mid'][:2]-c['mid'][:2])<.6]
        s=max([x['score']for x in L],default=-9.);return max(s,c['score'])if c.get('near')else s
    def tour(self):
        """The best place first. When the look from close by does not confirm the thing, the next place; at the end back to the one that looked best."""
        b=self.pick(self.scan());second=False;asked=0;seen=[];rounds=0
        while True:
            if(b is None or b['value']<SURE)and self.noun in SHAPED[2:]and len(self.shots)>asked and self.calls<SCAN:          # no shape fits: the model searches the pictures
                self.log.append(dict(stage='pictures searched',value=None if b is None else round(b['value'],2),first=asked))
                for v in self.shots[asked:]:self.detect(v,'scan')
                asked=len(self.shots);b=self.pick(self.best())
            if(b is None or b['value']<SURE)and not second and self.n<.55*self.budget:
                second=True;T=self.elsewhere();self.log.append(dict(stage='second place',to=None if T is None else T['poses'][-1].round(2).tolist()))
                if T is not None and self.go(T['poses'],'move',look=False,tol=.08)is not False:b=self.pick(self.scan());continue
            if b is None or len(seen)>=5:break
            c=b['c'];place=c['mid'][:2].copy()
            try:c=self.drive(b);self.halt(2);s=self.check(c)
            except Over:raise
            except Stop as e:s=-9.;self.log.append(dict(stage='place given up',why=str(e)))
            self.log.append(dict(stage='check',view=c['view'],there=round(c['there'],2),middle=round(c['middle'],2),value=round(float(s),2),step=self.n));seen.append((s,self.pose(),place));self.tried+=[place,c['mid'][:2].copy()]
            if s>=GOOD:return'stands at the front'
            b=self.pick(self.best())
            if not self.full and rounds<3 and(b is None or b['value']<GOOD)and self.n<.7*self.budget:           # the last look round had ended early at this place: the rest of the room is looked at from here
                rounds+=1;self.log.append(dict(stage='looks round again',value=None if b is None else round(b['value'],2)));b=self.pick(self.scan(True))
        if not seen:raise Stop('not found')
        s,p,_=max(seen,key=lambda x:x[0])
        if s>-9 and np.linalg.norm(p[:2]-self.pose()[:2])>.1:
            T=path(self.M,self.pose(),p)
            if T is not None and T['steps']<self.budget-self.n:self.go(T['poses'],'back',look=False)
        return'stands at the likeliest front'
    def closer(self,c,vs,goal):
        """One more look at the thing itself from nearby. It may move the stopping place along the same front, never to another front."""
        if'geo'in c:
            x=self.again(c)
            if x is not None:x['near']=2 if np.linalg.norm(self.pose()[:2]-goal[:2])<.4 else 1;self.log.append(dict(stage='closer look',dock=x['front']['pose'].round(3).tolist(),value=round(x['score'],2)))
            return x
        L=[x for x in(self.detect(v,'near')for v in vs)if x is not None]
        L=[x for x in L if x['front']['axis']==c['front']['axis']and np.linalg.norm(x['front']['pose'][:2]-goal[:2])<.7 and x['bad']<.4 and x['middle']>c['middle']-3]
        if not L:return None
        x=max(L,key=lambda x:(x['whole'],x['score']));a=x['front']['axis'];E=[e for e in(ends(y,a)for y in L)if e]
        lo=[e[0][0]for e in E if not e[0][1]];hi=[e[1][0]for e in E if not e[1][1]];full=bool(lo and hi)
        if E:                                          # each end from the pictures that show it
            w=max(e[1][0]-e[0][0]for e in E)
            if full:s0,w=(np.mean(lo)+np.mean(hi))/2,np.mean(hi)-np.mean(lo)
            elif lo or hi:w=max(w,self.look['w'][0]);s0=np.mean(lo)+w/2 if lo else np.mean(hi)-w/2
            else:s0=np.mean([e[0][0]+e[1][0]for e in E])/2
            x['place']=(a,float(s0),float(w),float(np.median([e[2]for e in E])))
        else:
            W=[y for y in L if y['whole']];full=bool(W)
            if W:t=np.array([-AX[a][1],AX[a][0]]);x['place']=(a,float(np.mean([y['core']@t for y in W])),x['width'],along(x,a)[2])
        F=self.face(x)
        if F and F['axis']==a:x['front']=F
        x['near']=2 if full and np.linalg.norm(self.pose()[:2]-goal[:2])<.4 else 1 if full else 0
        self.log.append(dict(stage='closer look',dock=x['front']['pose'].round(3).tolist(),place=[round(float(q),3)for q in x.get('place',())],full=full));return x
    def approach(self,goal):
        """A free pose near a goal that itself is not free: straight back from the front."""
        for d in np.arange(.06,.5,.06):
            q=np.r_[goal[:2]-d*np.array([np.cos(goal[2]),np.sin(goal[2])]),goal[2]]
            if self.M.fits(*q):return q
        return None
def run(text,v,send,grab,budget,judge=None):
    if not accepts(text):return dict(text=text,reason='not routed',steps=[],log=[])
    return finish(Run(text,v,send,grab,budget,judge))
def reach(noun,v,send,grab,budget,judge=None,closed=False):
    """Building block for other skills: stand square in front of the named thing. closed: the hand keeps holding. 'arrived' is the skill's own belief, from the pictures at the end."""
    assert noun in KIND,noun
    r=finish(Run('',v,send,grab,budget,judge,noun,closed));r['arrived']=r['reason']=='stands at the front';return r
def finish(q):
    r=q.report
    try:r['reason']=q.tour();q.halt(8)
    except Stop as e:r['reason']=str(e)
    except Done:r['reason']='native end'
    f=np.array([x for x in q.speed if x[0]>.95]);r['measured']=dict(full_drive_mm=round(1000*float(np.quantile(f[:,1],.75)),1)if len(f)>5 else None,full_drive_steps=len(f),turn_mrad=round(1000*float(np.quantile(q.spin,.75)),1)if len(q.spin)>5 else None)
    r.update(used=q.n,pictures=q.k,calls=q.calls,end=q.pose().round(3).tolist());return r
