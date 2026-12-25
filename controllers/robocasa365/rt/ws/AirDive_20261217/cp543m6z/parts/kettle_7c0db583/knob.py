"""Stove knobs from RGB-D, for any layout: knobs on the front face, on a slanted panel or on top of the stove.
Rules used: every stove shows several equal small protrusions in one row; a knob that is off points the same way as its neighbours;
seen from in front of its face a knob is closed clockwise and opened counter-clockwise, and it has a hard stop at off.
Names of burners only order the candidates. No simulator state, no task name, no clock."""
import re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Rot
import arm,see,plan
from pick import Hand,Stop,Done
NAMES=('rear left','rear center','rear right','front left','front center','front right','center','left','right')
C=.004                       # map cell
STAND=.17                    # hand to panel for the close look
def norm(t):return ' '.join(re.sub(r'[^a-z ]+',' ',t.casefold()).split())
def parse(text):
    """(on or off, burner name) or None. Only one plain sentence about one burner is accepted."""
    m=re.fullmatch(r'(?:please )?(?:turn|switch) (?:(on|off) the (?:(.+?) )?(?:burner|knob)|the (?:(.+?) )?(?:burner|knob) (on|off))(?: (?:of|on) the (?:stove|stovetop|cooktop))?',norm(text))
    if not m:return None
    state=m[1]or m[4];name=(m[2]or m[3]or'').replace('back','rear').replace('middle','center').replace('centre','center')
    name={'left front':'front left','right front':'front right','left rear':'rear left','right rear':'rear right','center front':'front center','center rear':'rear center'}.get(name,name)
    return(state,name)if name in NAMES else None
def accepts(text):return parse(text)is not None

# ---------- coarse: where are knobs, from the two shoulder cameras ----------
def _groups(items,along,across,tol):
    """Largest set of similar things in one row."""
    best=[]
    for a in items:
        g=[b for b in items if abs(b['c'][across]-a['c'][across])<tol and abs(b['c'][2]-a['c'][2])<.016 and .55<b['w']/a['w']<1.8 and .5<b['h']/a['h']<2.]
        g.sort(key=lambda b:b['c'][along]);keep=[]
        for b in g:
            if not keep or abs(b['c'][along]-keep[-1]['c'][along])>.045:keep.append(b)
        if len(keep)>len(best):best=keep
    return best
def _blobs(M,bg,sign,lo,hi,smin,smax):
    """Protrusions lo..hi over the local background of a height map. sign=+1: larger is nearer."""
    rel=sign*(M-bg);m=np.isfinite(rel)&(rel>lo)&(rel<hi);lab,n=nd.label(nd.binary_closing(np.pad(m,2),iterations=1)[2:-2,2:-2],np.ones((3,3)));out=[]
    for s,sl in enumerate(nd.find_objects(lab),1):
        k=(lab[sl]==s)&m[sl];h=[(q.stop-q.start)*C for q in sl]
        if k.sum()<14 or max(h)>smax or max(h)<smin or min(h)<.010:continue
        i,j=np.nonzero(k);out.append((sl[0].start+(i.min()+i.max())/2,sl[1].start+(j.min()+j.max())/2,h[0],h[1],float(np.quantile(rel[sl][k],.9)),int(k.sum())))
    return out
def _bg(M,size,q):
    """Local quantile of the measured cells, on every second cell. Empty cells do not vote."""
    r=size[0]//2,size[1]//2;P=np.pad(M,((r[0],r[0]),(r[1],r[1])),constant_values=np.nan);w=np.lib.stride_tricks.sliding_window_view(P,(2*r[0]+1,2*r[1]+1))[::2,::2,::max(1,r[0]//5),::4]
    sh=w.shape[:2];x=np.sort(w.reshape(*sh,-1),-1);n=np.isfinite(x).sum(-1);v=np.take_along_axis(x,np.clip((q*(n-1)).round().astype(int),0,None)[...,None],-1)[...,0]
    return np.repeat(np.repeat(v,2,0),2,1)[:M.shape[0],:M.shape[1]]
def back(P,base_z,B=.007):
    """Knobs on an upright panel behind the burners: equal small things in front of one upright plane."""
    p=P[(P[:,0]>.55)&(P[:,0]<1.45)&(abs(P[:,1])<.80)&(P[:,2]>base_z+.05)&(P[:,2]<base_z+.33)];best=None
    if len(p)<400:return None
    h,e=np.histogram(p[:,0],np.arange(.55,1.454,.004));h=np.convolve(h,[1,1,1],'same');pk=[i for i in np.argsort(-h)if h[i]>250 and h[i]==h[max(0,i-3):i+4].max()][:6];nz,ny=int(.28/B)+1,int(1.6/B)+1
    for i in pk:
        x=float(np.median(p[abs(p[:,0]-e[i]-.002)<.006,0]));q=p[(p[:,0]>x-.07)&(p[:,0]<x+.006)];a=((q[:,2]-base_z-.05)/B).astype(int);b=((q[:,1]+.80)/B).astype(int);M=np.zeros((nz,ny));O=M.copy();r=x-q[:,0];np.add.at(M,(a,b),r>.006);np.add.at(O,(a,b),r<=.006)
        lab,n=nd.label(M>O,np.ones((3,3)));it=[]
        for s,sl in enumerate(nd.find_objects(lab),1):
            hh,w=[(t.stop-t.start)*B for t in sl];k=lab[a,b]==s;k&=r>.006
            if not(.013<hh<.062 and .013<w<.062)or k.sum()<8:continue
            t=q[k];c=np.array([np.quantile(t[:,0],.1),(t[:,1].min()+t[:,1].max())/2,(t[:,2].min()+t[:,2].max())/2]);u=np.hypot(*(q[:,1:]-c[1:]).T)
            if ((u>.03)&(u<.055)&(r<=.006)).sum()<10:continue        # the plane itself must be seen around it
            it.append(dict(c=c,w=max(w,hh),h=float(x-c[0]),n=int(k.sum())))
        g=_groups(it,1,0,.02)
        if len(g)>2 and(best is None or len(g)>len(best)):best=g
    return best
def coarse(P,base_z=.92):
    """Knob rows in the base frame: dict(kind='front'|'top', knobs=[dict(c,w,h)])."""
    out=[]
    k=(P[:,0]>.05)&(P[:,0]<1.0)&(abs(P[:,1])<.72)&(P[:,2]>base_z-.22)&(P[:,2]<base_z+.02);p=P[k]
    nz,ny=int(.24/C),int(1.44/C);G=np.full((nz,ny),np.nan);i=((p[:,2]-base_z+.22)/C).astype(int).clip(0,nz-1);j=((p[:,1]+.72)/C).astype(int).clip(0,ny-1);o=np.argsort(-p[:,0]);G[i[o],j[o]]=p[o,0]
    if np.isfinite(G).sum()>200:
        it=[]
        for a,b,h,w,r,n in _blobs(G,_bg(G,(5,41),.65),-1,.008,.060,.020,.068):
            z=base_z-.22+(a+.5)*C;y=-.72+(b+.5)*C;q=p[(abs(p[:,1]-y)<w/2+C)&(abs(p[:,2]-z)<h/2+C)];it.append(dict(c=np.array([np.quantile(q[:,0],.1),y,z]),w=max(w,h),h=r,n=n))
        g=_groups(it,1,0,.03)
        if len(g)>1:out.append(dict(kind='front',row='y',knobs=g))
    # a panel that stands up behind the burners: small things sticking out of an upright face, all at one depth
    g=back(P,base_z)
    if g:out.append(dict(kind='back',row='y',knobs=g))
    k=(P[:,0]>.12)&(P[:,0]<1.0)&(abs(P[:,1])<.72)&(P[:,2]>base_z-.015)&(P[:,2]<base_z+.075);p=P[k]
    nx=int(.90/C);H=np.full((nx,ny),np.nan);i=((p[:,0]-.12)/C).astype(int).clip(0,nx-1);j=((p[:,1]+.72)/C).astype(int).clip(0,ny-1);o=np.argsort(p[:,2]);H[i[o],j[o]]=p[o,2]
    it=[]
    for a,b,h,w,r,n in _blobs(H,_bg(H,(21,21),.4),1,.009,.055,.014,.062):
        x=.12+(a+.5)*C;y=-.72+(b+.5)*C;q=p[(abs(p[:,0]-x)<h/2+C)&(abs(p[:,1]-y)<w/2+C)];it.append(dict(c=np.array([x,y,np.quantile(q[:,2],.95)]),w=max(w,h),h=r,n=n))
    g=_groups(it,1,0,.022)      # knobs on top stand in one row along the front
    if len(g)>2:out.append(dict(kind='top',row='y',knobs=g))
    out.sort(key=lambda g:-sum(min(k['n'],40)for k in g['knobs'])-1000*(len(g['knobs'])>2));return out
def flames(P,C_,z=.92):
    """Points with the colour of a lit burner, just above the stove."""
    r,g,b=C_.astype(float).T;k=(P[:,2]>z-.01)&(P[:,2]<z+.10)&(P[:,0]>.15)&(P[:,0]<1.2)&(abs(P[:,1])<.8)&(b>70)&(b>1.4*r)&(b>1.35*g)
    return P[k]
def glow(P,C_,z=.92):
    """Points with the dark red of a heated plate or ring at stove level. Red things exist too, so only what was not red before the turn counts (see lit)."""
    r,g,b=C_.astype(float).T;k=(P[:,2]>z-.02)&(P[:,2]<z+.05)&(P[:,0]>.15)&(P[:,0]<1.2)&(abs(P[:,1])<1.)&(r>45)&(r>1.9*g)&(r>1.9*b)
    return P[k]

# ---------- fine: the wrist camera in front of the panel ----------
def panel_frame(n):
    """u to the right and v up for somebody looking at the panel; the hand looks along -n."""
    u=np.cross([0,0,1.],n)if abs(n[2])<.8 else np.array([0,-1.,0]);u=u-(u@n)*n;u/=np.linalg.norm(u);return u,np.cross(n,u)
def plane(P,centres,n0,seed=0):
    """Panel plane around the knobs: the most populated plane near the expected direction."""
    d=np.min([np.linalg.norm(P-c,axis=1)for c in centres],0);q=P[(d<.075)&(d>.012)]
    if len(q)<60:return None
    g=np.random.default_rng(seed);best=(0,None)
    for _ in range(260):
        a,b,c=q[g.choice(len(q),3,replace=False)];n=np.cross(b-a,c-a);l=np.linalg.norm(n)
        if l<1e-5:continue
        n=n/l;n=n if n@n0>0 else -n
        if n@n0<.75:continue
        k=int((abs((q-a)@n)<.0018).sum())
        if k>best[0]:best=(k,(n,a))
    if best[1]is None or best[0]<40:return None
    n,a=best[1];k=abs((q-a)@n)<.0022;m=q[k].mean(0);n2=np.linalg.svd(q[k]-m,full_matrices=False)[2][2];n2=n2 if n2@n0>0 else -n2;return n2,m
def fine(P,centres,n0):
    """Every knob in the close view: centre on the panel, direction of its bar, height, and where fingers can hold it."""
    f=plane(P,centres,n0)
    if f is None:return None,[]
    n,o=f;u,v=panel_frame(n);d=np.min([np.linalg.norm(P-c,axis=1)for c in centres],0);P=P[d<.16];h=(P-o)@n;a=(P-o)@u;b=(P-o)@v;s=.002;out=[]
    lo=np.array([a.min(),b.min()]);S=(int((np.ptp(a))/s)+2,int(np.ptp(b)/s)+2);H=np.full(S,np.nan);i=((a-lo[0])/s).astype(int);j=((b-lo[1])/s).astype(int);r=np.argsort(h);H[i[r],j[r]]=h[r]
    idx=nd.distance_transform_edt(~np.isfinite(H),return_distances=True,return_indices=True);H=np.where(idx[0]<=1.6,H[idx[1][0],idx[1][1]],np.nan)
    lab,m=nd.label(np.isfinite(H)&(H>.007)&(H<.07))
    for q,sl in enumerate(nd.find_objects(lab),1):
        k=lab[sl]==q;e=[(x.stop-x.start)*s for x in sl]
        if k.sum()<40 or max(e)>.075 or max(e)<.018 or min(e)<.008 or any(x.start<=1 or x.stop>=S[t]-1 for t,x in enumerate(sl)):continue
        i,j=np.nonzero(k);hh=H[sl][k];xy=np.c_[(i+sl[0].start+.5)*s+lo[0],(j+sl[1].start+.5)*s+lo[1]];top=float(np.quantile(hh,.97));body=(xy.min(0)+xy.max(0))/2;best=None
        for t in(.45,.55,.65,.75,.85):
            w=xy[hh>max(.008,t*top)]
            if len(w)<12:break
            c=w.mean(0);val,vec=np.linalg.eigh(np.cov((w-c).T));A=vec[:,1];B=vec[:,0];pa,pb=(w-c)@A,(w-c)@B;c=c+A*(pa.min()+pa.max())/2+B*(np.quantile(pb,.02)+np.quantile(pb,.98))/2;half=(np.quantile(pb,.98)-np.quantile(pb,.02))/2+s/2
            ratio=float(np.ptp(pa)+s)/(2*half);ta,tb=(xy-c)@A,abs((xy-c)@B);side=hh[(abs(ta)<.012)&(tb>half+.003)&(tb<.034)];floor=float(np.quantile(side,.95))if len(side)>3 else 0.;tip=max(.003,floor+.0015);over=top-tip
            if over<.0065 or half>.034:continue
            sc=min(ratio,3.)+min(over,.02)*40-(half>.02)*.5
            if best is None or sc>best['score']:best=dict(score=sc,ratio=ratio,half=float(half),tip=tip,over=over,ang=float(np.arctan2(A[1],A[0])%np.pi),at=c,length=float(np.ptp(pa)))
        if best is None:
            half=max(e)/2
            if half>.036:continue
            best=dict(score=0.,ratio=1.,half=half,tip=.003,over=top-.003,ang=np.pi/2,at=body,length=2*half)
        best.update(p=o+best['at'][0]*u+best['at'][1]*v,top=top,size=max(e));out.append(best)
    return dict(n=n,o=o,u=u,v=v),out
def members(ks,row,n):
    """Only what belongs to the row of knobs found before: on its line and of the same height. Pan grates and trims next to the knobs look like bars too."""
    flat=lambda x:x-(x@n)[...,None]*n if x.ndim>1 else x-(x@n)*n
    W=flat(np.array(row));ks=[dict(k,f=flat(k['p']))for k in ks];near=[k for k in ks if np.linalg.norm(W-k['f'],axis=1).min()<.030]
    if not near:return[]
    top=float(np.median([k['top']for k in near]));out=[k for k in ks if abs(k['top']-top)<max(.003,.16*top)]
    if len(W)>1:
        D=np.linalg.norm(W[:,None]-W[None],axis=-1);i,j=np.unravel_index(D.argmax(),D.shape);d=(W[j]-W[i])/D[i,j];out=[k for k in out if np.linalg.norm((k['f']-W[i])-((k['f']-W[i])@d)*d)<.024]
    return out
def turned(k,ref):
    """Smallest non-negative opening angle that explains the bar: counter-clockwise from the off direction, between 0 and half a turn."""
    return float((k['ang']-ref)%np.pi)
def reference(ks,kind_top,default=np.pi/2):
    """Off direction: shared by most knobs in view. Upright (away from the user on a top panel) when there is nothing to compare."""
    a=[k['ang']for k in ks if k['ratio']>1.5]
    if not a:return default
    n=[sum(abs((x-y+np.pi/2)%np.pi-np.pi/2)<.12 for y in a)for x in a];up=[abs((x-default+np.pi/2)%np.pi-np.pi/2)<.12 for x in a]
    i=int(np.argmax([c+.6*w for c,w in zip(n,up)]));return a[i]if n[i]>1 or up[i]else default

# ---------- choice ----------
ORDER=[('front left','rear left','rear right','front right'),('front left','front center','rear center','front right'),('front left','rear left','center','rear right','front right'),
       ('front left','front center','rear center','rear right','front right'),('left','front center','rear center','rear right','front right'),('front left','rear left','front center','rear center','rear right','front right')]
def readings(kn,kind):
    """All usual readings of a row: (weight, {member: burner name, or None for an oven knob}). An oven below adds two knobs that are no burner knobs
    (timer, temperature), mostly in the middle, sometimes at one end behind a wider gap. One hidden member may be missing in a wide gap."""
    y=np.array([c[1]for c in kn]);o=np.argsort(-y);Y=-y[o];n=len(o);out=[]
    if n<3:return out
    g=np.diff(Y);med=np.median(g);rows=[(1.,list(range(n)),g)]
    for j in np.nonzero(g>1.6*med)[0]:rows.append((.45,list(range(j+1))+[None]+list(range(j+1,n)),np.r_[g[:j],g[j]/2,g[j]/2,g[j+1:]]))
    for w0,idx,gg in rows:
        N=len(idx);m=np.median(gg)
        for t in ORDER:
            M=len(t)
            def add(w,s):
                r={}
                for q,k in enumerate(idx):
                    if k is not None:r[int(o[k])]=t[q]if q<s else None if q<s+N-M else t[q-(N-M)]
                out.append((w0*w,r))
            if kind=='top'and M==N:add(1.,M)
            if kind=='back'and M==4 and N in(4,6):add(1.,4 if N==4 else 2)      # burner knobs left and right of the display, with or without a pair beside it
            if kind=='front'and M==N:add(.04,M)
            if kind=='front'and M+2==N:
                for s in range(0,M+1):                        # the pair stands before burner knob s
                    if s in(1,M-1):continue
                    if s in(0,M):w=(.06 if s==0 else .13)*np.exp(3.*(gg[1 if s==0 else M-1]/m-1))
                    else:w=.8*({2:.65,3:.28,4:.07}[s]if M==6 else 1./(M-3))*np.exp(1.*((gg[s-1]+gg[s+1])/2/m-1))
                    add(w,s)
    return out
def same(a,b):
    """Names that may mean one burner when the place is only roughly known: a middle burner is front, rear or plain center, a lone side burner is left or right."""
    return a==b or a is not None and b is not None and(a.split()[-1]==b.split()[-1]and(' 'not in a or' 'not in b))
def layout(kn,name,kind,seen=()):
    """Chance of every row member to be the knob of the named burner, given what earlier turns showed: seen = [(member, name of the burner that lit up or None)]."""
    out=np.zeros(len(kn))
    for w,r in readings(kn,kind):
        for i,b in seen:w*=1. if i not in r else(1. if same(r[i],b)else .02)if b is not None else(1. if r[i]is None else .15)
        for i,b in r.items():
            if same(b,name):out[i]+=w
    return out/out.sum()if out.sum()>0 else out
def prior(kn,name,kind,seen=()):
    """Order of candidate knobs for a burner name, low is good. Layout first, plain left-right position when the row fits no usual layout."""
    y=np.array([c[1]for c in kn]);n=len(y);r=(y.max()-y)/max(1e-6,np.ptp(y));want=dict(left=0.,right=1.,center=.5).get(name.split()[-1],.5)
    if n>3 and' 'in name and want!=.5:want=want+(0. if name.startswith('front')else 1.)*(1. if want==0. else -1.)/(n-1)
    return .3*abs(r-want)+1.-layout(kn,name,kind,seen)
def nearest(kn,at,kind):
    """Name of the burner under a thing at (x,y), seen from the row of knobs: columns by the middle of the row, front or rear by the distance behind the knobs."""
    x=float(np.median([c[0]for c in kn]));y=np.array([c[1]for c in kn]);u=(y.max()+y.min())/2-at[1];deep=x-at[0]<.27 if kind=='back'else at[0]-x>(.33 if kind=='front'else .24)
    side='center'if abs(u)<.09 else'left'if u<0 else'right';return('rear 'if deep else'front ')+side
class Knob:
    far=STAND;fronts=(.50,.56,.62);nearer=.02;force=False
    def __init__(self,text,v,send,grab,budget,want=None,hand=None,start=None,rows=(),spots=()):
        self.spots=[np.asarray(x,float)[:2]for x in spots];self.log=[]if hand is None else hand.log;self.h=hand or Hand(v,send,budget,self.log);self.v=v;self.grab=grab;self.k=0;self.rep=dict(text=text,log=self.log,looks=[],turns=[]);self.want=want;b=start or self.h.s;self.base0=see.tow(b,np.zeros(3));self.ahead=see.tow(b,np.array([1.,0,0]))-self.base0;self.rows0=list(rows);self.seen=[];self.red=np.zeros((0,3))
    def shot(self,cam,tag):self.k+=1;return self.grab('k%d_%s_%s'%(self.k,tag,cam),camera=cam)
    def scene(self,first=None):
        S=see.Scene();h=self.h
        for c in('left','right'):S.add(first if c=='left'and first is not None else self.shot(c,'view'),h.q)
        self.S=S;return S.points()
    def B(self,n):
        """Hand frame that looks straight at the panel; its roll angle grows clockwise for the user."""
        u,v=panel_frame(n);return np.stack((u,-v,-n),1)
    def arc(self,q,p,B,a0,goal):
        """How far from roll a0 towards goal the arm can turn at p with continuous joints."""
        a=a0;s=np.sign(goal-a0);z0=self.h.s['base'][2]
        while abs(goal-a)>1e-6:
            b=a+s*min(.10,abs(goal-a));q2,e,r,l=arm.solve(q,p-[0,0,z0],B@Rot.from_euler('z',b).as_matrix(),n=30)
            if e>.004 or r>.03 or l<.06:break
            q,a=q2,b
        return a,q
    def stand(self,p,n,span,first):
        """Base shift that puts the knob where the hand can look at it and turn it. Judged with arm kinematics only."""
        z0=self.h.s['base'][2];B=self.B(n);out=[];front=n[0]<-.5
        for X in((.60,.66,.72,.78,.84,.90)if front and p[2]>.95 else self.fronts if front else(.42,.48,.54,.60,.66)):
            for Y in(-.30,-.22,-.14,0.,.14,.22,.30):
                off=np.array([p[0]-X,p[1]-Y])
                if (see.tow(self.h.s,np.r_[off,0.])-self.base0)@self.ahead>self.nearer+.05*(p[2]>.95 and front):continue        # never nearer to the stove than at the start
                t=np.array([X,Y,p[2]]);best=None
                for a in np.arange(-180,180,45.)*np.pi/180:
                    R=B@Rot.from_euler('z',a).as_matrix();q,e,r,l=arm.solve(arm.START,t+n*self.far-[0,0,z0],R,n=90)
                    if e>.004 or r>.03 or l<.12:continue
                    q2,e,r,l=arm.solve(q,t+n*.02-[0,0,z0],R,n=60)
                    if e>.004 or r>.03 or l<.06:continue
                    hi=self.arc(q2,t,B,a,a+2*np.pi)[0];lo=self.arc(q2,t,B,a,a-2*np.pi)[0];w=min(hi-lo,2*np.pi)
                    if best is None or w>best[0]+.1:best=(w,a)
                    if w>5.:break
                if best is not None and best[0]>1.2:out.append((min(best[0],4.6)-1.2*np.linalg.norm(off-[min(0,off[0]),0])-.6*abs(off[0]),off,best))
        out.sort(key=lambda x:-x[0]);return out
    def ways(self,p0,R0,p1,R1,n):
        """Hand paths from the start posture to a pose in front of the panel: straight, over a point near the arm, or turning first."""
        up=max(p0[2],p1[2]+.12);mid=Rot.from_rotvec(.5*Rot.from_matrix(R1@R0.T).as_rotvec()).as_matrix()@R0
        near=np.array([min(p0[0],p1[0])-.02,(p0[1]+p1[1])/2,up]);x=min(p0[0],p1[0]);pre=p1+n*.06
        W=[[(p1,R1)],[(pre,R1),(p1,R1)],[(np.r_[p0[:2],up],mid),(p1,R1)],[(near,mid),(np.r_[p1[:2],up],R1),(p1,R1)],[(np.r_[x,p1[1],up],R0),(np.r_[x,p1[1],up],mid),(p1,R1)],
           [(np.r_[p1[0],p1[1],up],R0),(np.r_[p1[0],p1[1],up],R1),(p1,R1)],[(np.r_[p1[0],p1[1],up],mid),(p1,R1)],[(np.r_[.40,p1[1]*1.3,up-.05],mid),(np.r_[.40,p1[1]*1.3,(up+p1[2])/2],R1),(p1,R1)]]
        return W
    def reach(self,c,n,tol=2):
        """Base shift, hand path and roll that end in front of knob c with room to turn there. All judged before anything moves."""
        h=self.h;P=self.S.points()[0];z0=h.s['base'][2];B=self.B(n);p0,R0=h.pose();best=None;notes=[];tried=0;stands=self.stand(c,n,None,None)[:9]
        for extra in(.03,.012,0.):      # first with room to spare around the arm: what stands on the burner must stay there
            plan.EXTRA[0]=extra
            try:best,k=self.reach_(c,n,tol,stands)
            finally:plan.EXTRA[0]=0.
            notes+=k
            if best is not None:self.rep.setdefault('spare',[]).append(extra);break
        return best,notes
    def reach_(self,c,n,tol,stands):
        h=self.h;P=self.S.points()[0];z0=h.s['base'][2];B=self.B(n);p0,R0=h.pose();best=None;notes=[];tried=0
        for sc,off,(w,a0) in stands:
            if not plan.shift_ok(P,np.r_[off,0.],h.q,z0):notes.append((off.round(2).tolist(),'shift'));continue
            o3=np.r_[off,0.];t=c-o3;Q=P-o3;Rt=plan.Router(Q[np.linalg.norm(Q-t,axis=1)>.03],z0,h.q);end=t+n*self.far
            for a in sorted({round(a0+x,3)for x in(0,np.pi/2,-np.pi/2,np.pi)},key=lambda a:Rot.from_matrix(B@Rot.from_euler('z',a).as_matrix()@R0.T).magnitude()):
                R1=B@Rot.from_euler('z',a).as_matrix();bad=Rt.end(h.q,end,R1,.08,tol)
                if bad:notes.append((off.round(2).tolist(),a,bad));continue
                qg=arm.solve(arm.START,end-[0,0,z0],R1,n=90)[0];m=max(3,int(np.ceil(np.abs(qg-h.q).max()/.45)));J=[arm.chain(h.q+(qg-h.q)*i/m)[:2]for i in range(1,m)];J=[(x+[0,0,z0],X)for x,X in J]+[(end,R1)]      # straight in the joints: no stop can be met
                for k,W in enumerate([J,*self.ways(p0,R0,end,R1,n)]):
                    q,x,R,ok,room_=h.q,p0,R0,True,9.;tried+=1
                    for b,Rb in W:
                        q,why,f,l=Rt.leg(q,x,R,b,Rb,.08,tolerate=tol)
                        if q is None:ok=False;notes.append((off.round(2).tolist(),a,k,why,round(f,2)));break
                        x,R=b,Rb;room_=min(room_,l)
                    if not ok:continue
                    q2,e,r,l=arm.solve(q,t+n*.02-[0,0,z0],R1,n=60)
                    if e>.004 or r>.03 or l<.05:continue
                    room_=min(room_,l);room=min(2*np.pi,self.arc(q2,t+n*.02,B,a,a+2*np.pi)[0]-self.arc(q2,t+n*.02,B,a,a-2*np.pi)[0]);v=min(room,3.6)-.4*abs(off).sum()-.05*(1 if W is J else len(W))+8*min(room_,.35)      # far from the joint stops: the arm drifts a little from the planned posture
                    if best is None or v>best[0]:best=(v,off,W,a,room,room_)
                    break
            if best is not None and(best[4]>3. and best[5]>.25 or tried>60):break
        return best,notes
    def move(self,W,tag):
        for x,R in W[:-1]:self.h.follow(x,R,tag,tol=.012,rot=.10)
        x,R=W[-1];self.h.follow(x,R,tag,tol=.004,rot=.05);return float(np.linalg.norm(self.h.pose()[0]-x))
    def back(self,n,dist,tag):
        p,R=self.h.pose();self.h.follow(p+n*dist,R,tag,tol=.012,rot=.12)
    def look(self,row,n0,at,tag):
        """Close picture with the wrist camera, all knobs in it."""
        v=self.shot('wrist',tag);P=see.cloud(v).reshape(-1,3);L=(P-see.tob(v,v['hand']))@see.handrot(v);P=P[np.isfinite(P).all(1)&(L[:,2]>.03)]
        f,ks=fine(P,row,n0);self.close_cloud=P;seen=len(ks);ks=members(ks,row,f['n'])if ks else ks
        self.rep['looks'].append(dict(tag=tag,seen=seen,n=None if f is None else f['n'],knobs=[dict(p=k['p'],deg=round(np.rad2deg(k['ang'])),ratio=round(k['ratio'],2),half_mm=round(1000*k['half'],1),tip_mm=round(1000*k['tip'],1),top_mm=round(1000*k['top'],1))for k in ks]));return f,ks
    def twist(self,p,B,a0,goal,q):
        """Turn the held knob to roll goal. Ends early when neither knob nor hand moves on. Returns the roll reached."""
        h=self.h;s=np.sign(goal-a0);ref=a0;best=a0;still=0
        s0={q:np.array(h.s[q])for q in('base','quat')};p0=p.copy()
        def roll():R=h.pose()[1];M=B.T@R;return a0+(np.arctan2(M[1,0],M[0,0])-a0+np.pi)%(2*np.pi)-np.pi
        now=roll();last=now
        while still<16:
            ref+=s*.055 if s*(ref-now)<.30 else 0.;ref=goal if s*(ref-goal)>0 else ref
            p=see.tob(h.s,see.tow(s0,p0));x,R=h.pose();RR=B@Rot.from_euler('z',ref).as_matrix();h.tick(np.clip(1.1*(p-x),-.02,.02),np.clip(1.1*Rot.from_matrix(RR@R.T).as_rotvec(),-.35,.35),'turn')
            r=roll();now=last+((r-last+np.pi)%(2*np.pi)-np.pi);last=now
            if h.gap()<.0025:h.note('turn',0,p,'lost');return now,'lost'
            if s*(now-best)>.012:best=now;still=0
            else:still+=1
            if s*(goal-now)<.04:return now,'reached'
        return now,'stopped'
    def crowded(self,p,n,R):
        """Does something stand next to the knob (a pan) where the hand would be? From the close picture."""
        P=self.close_cloud;h=(P-p)@n;side=np.linalg.norm((P-p)-h[:,None]*n,axis=1);Q=P[(h>.012)&(side>.030)&(h<.16)];return int(sum(plan.touching(Q,p,R,.08,.0,.0)))if len(Q)else 0
    def nudge(self,k,f,sense,amount,info):
        """Turn the knob with closed fingers against the flank of its bar near one end; the hand keeps its narrow side towards a pan. Returns the angle turned."""
        h=self.h;n=f['n'];u,v=f['u'],f['v'];B=self.B(n);c=k['p']+n*(k['tip']+.0118);x0,R0=h.pose();M=B.T@R0;now=np.arctan2(M[1,0],M[0,0]);z0=h.s['base'][2];best=None
        side=k['half']+.0125;along=min(.013,.36*k['length']);d2=lambda a:np.cos(a)*u+np.sin(a)*v
        def tip(a,lead=0.):t=-sense*np.array([-np.sin(a),np.cos(a)]);e=np.array([np.cos(a),np.sin(a)]);w=e*along-t*(side-lead);return c+w[0]*u+w[1]*v      # t: way the bar end moves (closing is clockwise)
        for r in(0.,np.pi,-np.pi):
            R=B@Rot.from_euler('z',r).as_matrix()
            for a in(k['ang'],k['ang']+np.pi):
                w=0;q=h.q;ok=True
                for s in np.linspace(0,1,7):
                    x=tip(a-sense*s*amount);w+=self.crowded(x,n,R);q,e,rr,l=arm.solve(q,x-[0,0,z0],R,n=60);ok&=e<.004 and rr<.03 and l>.04
                if ok and(best is None or w+.5*abs(r-now)<best[0]):best=(w+.5*abs(r-now),r,a)
        if best is None:info['nudge']='no pose';return 0.
        _,r,a=best;R=B@Rot.from_euler('z',r).as_matrix();h.close=1.;s0=tip(a,-.006);h.follow(s0+n*.09,R,'face bar',tol=.004,rot=.06);h.follow(s0+n*.025,R,'line up bar',tol=.003,rot=.05,cap=.014,slack=16);h.follow(s0,R,'beside bar',tol=.003,rot=.06,cap=.008,slack=12)
        info['beside_mm']=round(1000*float(np.linalg.norm(h.pose()[0]-s0)),1)
        if info['beside_mm']>9.:self.back(n,.09,'leave');h.close=0.;info['nudge']='blocked';return 0.
        def at():
            w=h.pose()[0]-c;w=np.array([w@u,w@v]);return np.arctan2(w[1],w[0])
        zero=at();goal=a-sense*amount;ref=a;last=zero;gone=0.;most=0.;still=0
        while still<18:
            ref=ref-sense*.05 if abs(ref-(a-sense*max(gone,0.)))<.40 else ref
            if sense*(ref-goal)<0:ref=goal
            x,Rn=h.pose();g=tip(ref,.004);h.tick(np.clip(1.3*(g-x),-.02,.02),np.clip(1.1*Rot.from_matrix(R@Rn.T).as_rotvec(),-.35,.35),'push bar')
            b=at();gone+=-sense*((b-last+np.pi)%(2*np.pi)-np.pi);last=b
            if gone>most+.010:most=gone;still=0
            else:still+=1
            if gone>amount-.06:break
        info.update(nudge=round(most,2),bar_from=round(float(a),2));self.back(n,.09,'leave');h.close=0.;return float(max(0.,most))
    def turn(self,k,f,sense,amount):
        """Grasp across the bar and turn. sense +1 closes, -1 opens. Regrasps until amount is done. Returns the angle turned."""
        h=self.h;B=self.B(f['n']);p=k['p']+f['n']*(k['tip']+.0093);total=0.;info=dict(at=k['p'],want=amount*sense,parts=[]);self.rep['turns'].append(info)
        # the pads close along the hand x axis, which must cross the bar. Bar angle in the panel (u,v) is ang; hand x at roll a points to (cos a,-sin a) there.
        base=-(k['ang']+np.pi/2);x0,R0=h.pose();M=B.T@R0;now=np.arctan2(M[1,0],M[0,0]);z0=h.s['base'][2];opts=[]
        for a in[base+j*np.pi for j in range(-3,4)]:
            if abs(a-now)>2.*np.pi:continue
            q=h.q;ok=True
            e_,q=self.arc(q,x0,B,now,a)                     # the hand rolls in front of the panel first
            if abs(e_-a)>.02:continue
            q,e,r,l=arm.solve(q,p-[0,0,z0],B@Rot.from_euler('z',a).as_matrix(),n=60)
            if e>.004 or r>.03 or l<.05:continue
            end,_=self.arc(q,p,B,a,a+sense*amount);opts.append((min(sense*(end-a),amount)-.05*abs(a-now),a,sense*(end-a)))
        if not opts:info['why']='no hand pose at the knob';return 0.
        _,a,reach=max(opts);info.update(roll=a,reach=reach);wide=min(.08,2*k['half']+.034);h.close=0.
        for o in(0,):
            R=B@Rot.from_euler('z',a).as_matrix();full=[B@Rot.from_euler('z',a+sense*t*amount).as_matrix()for t in(0.,.25,.5,.75,1.)];info['crowd']=[self.crowded(p,f['n'],X)for X in full]
            if max(info['crowd'])>14 and sense<0 and amount>.6:      # less of a turn may keep the hand clear of what stands there
                good=[t*amount for t,c in zip((0.,.25,.5,.75,1.),info['crowd'])if max(info['crowd'][:info['crowd'].index(c)+1])<=14]
                if good and max(good)>.5:amount=max(good);info['less']=round(amount,2);info['crowd']=[0]
            if max(info['crowd'])>14 or self.force:return self.nudge(k,f,sense,amount,info)
            h.follow(p+f['n']*max(.07,self.far-.09),R,'face knob',tol=.004,rot=.05)
            ok=h.follow(p+f['n']*.035,R,'line up',tol=.0025,rot=.04,cap=.012,slack=16)
            if ok or np.linalg.norm(h.pose()[0]-p-f['n']*.035)<.004:h.follow(p,R,'enter',tol=.0025,rot=.04,cap=.007,slack=16)
            info['enter_mm']=round(1000*float(np.linalg.norm(h.pose()[0]-p)),1)
            if info['enter_mm']>9.:self.back(f['n'],.09,'leave');info['why']='blocked on the way in';return self.nudge(k,f,sense,amount,info)
            h.grip(1,14,'hold');info['gap_mm']=round(1000*h.gap(),1)
            if h.gap()<.0025:h.grip(0,8,'open');self.back(f['n'],.09,'leave');info['why']='nothing between the fingers';return total
            end,why=self.twist(p,B,a,a+sense*min(amount,max(.3,reach)),h.q);total=sense*(end-a);info['parts'].append((round(total,2),why))
            h.grip(0,9,'open');self.back(f['n'],.09,'leave')
        return total
    def front(self,K,at):
        """Only what does not lie over a burner; nothing at all when the row runs behind the front burners."""
        if not self.spots:return K
        K=[k for k in K if all(np.linalg.norm(at(k)[:2]-b)>.115 for b in self.spots)];d=[(b-self.base0[:2])@self.ahead[:2]for b in self.spots]
        return K if K and np.median([(at(k)-self.base0)@self.ahead for k in K])<min(d)-.03 else[]
    def again(self,k,f):
        """Second look at a knob after a turn: the fingers may have slipped. Returns the knob as it stands now, or None."""
        h=self.h;h.close=0.;p,R=h.pose();h.follow(k['p']+f['n']*self.far,R,'look again',tol=.012,rot=.08);f2,ks=self.look([see.tob(h.s,w)for w in self.W],f['n'],None,'again%d'%len(self.rep['looks']))
        ks=[x for x in ks if np.linalg.norm(x['p']-k['p'])<.03]
        return(min(ks,key=lambda x:np.linalg.norm(x['p']-k['p'])),f2)if ks and f2 is not None else(None,None)
    def row(self,P,kind=None):
        """Knob rows seen now, joined with what was known in the world frame."""
        g=coarse(P);new=[]
        for x in g:      # bars of a pan support look like knobs on top; they lie over a burner
            if x['kind']=='top':x['knobs']=self.front(x['knobs'],lambda k:see.tow(self.h.s,k['c']))
        g=[x for x in g if(kind is None or x['kind']==kind)and len(x['knobs'])>(1 if len(self.W)>2 or x['kind']=='front'else 2)]
        old=np.array(self.W)
        def fits(w):
            """On the line and at the height of the row known so far, and no closer to a member than knobs stand."""
            if len(old)<3:return not len(old)or abs(w[2]-np.median(old[:,2]))<.03
            D=np.linalg.norm(old[:,None]-old[None],axis=-1);i,j=np.unravel_index(D.argmax(),D.shape);d=(old[j]-old[i])/D[i,j];e=(w-old[i])-((w-old[i])@d)*d;s=np.sort(old@d);gap=np.median(np.diff(s))
            return np.linalg.norm(e)<.022 and np.linalg.norm(old-w,axis=1).min()>.62*gap
        for x in g[:3]:
            m=[see.tow(self.h.s,k['c'])for k in x['knobs']];m=[w for w in m if all(np.linalg.norm(w-y)>.045 for y in self.W)and fits(w)]
            if m or not len(old):self.W+=m;new=[w.round(3).tolist()for w in m];break
        self.rep.setdefault('rows',[]).append(dict(kind=g[0]['kind']if g else None,others=len(g)-1,new=new));return g[0]['kind']if g else None
    def fire(self,P,Cl):
        """Blue flames or a red plate that were not there before the first turn, in the world frame."""
        F=see.tow(self.h.s,np.vstack((flames(P,Cl),glow(P,Cl))))
        if len(F)and len(self.red):
            from scipy.spatial import cKDTree
            F=F[cKDTree(self.red).query(F)[0]>.02]
        return F
    def lit(self,at):
        """Fire within .17 m of a point: True, fire only elsewhere: False, no fire to be seen: None (hidden, or no burner knob). Also where it burns."""
        P,Cl,_=self.scene();F=self.fire(P,Cl);return self.judge(F,at)
    def judge(self,F,at):
        if len(F)<12:return None,None
        d=np.linalg.norm(F[:,:2]-at[:2],axis=1);near=d<.17
        if len(self.spots)>1:      # fire of the burner next to it is not fire under the vessel
            B=np.array(self.spots);own=int(np.argmin(np.linalg.norm(B-at[:2],axis=1)));near&=np.linalg.norm(F[:,None,:2]-B[None],axis=2).argmin(1)==own
        m=np.median(F[~near]if(~near).sum()>=12 else F,0);return(True if near.sum()>=8 else False),m
    def peek(self,at):
        """The hand camera looks at the foot of the vessel from low in front, because the vessel hides the fire under it from the shoulder cameras."""
        h=self.h;P=self.S.points()[0];r=plan.Router(P,h.s['base'][2],h.q);p,A=h.pose();a=see.tob(h.s,at)
        for tilt,back in((.95,.24),(.75,.22),(1.1,.28)):
            for yaw in(np.pi/2,np.pi/2+.6,np.pi/2-.6):
                R=plan.nearest(plan.frame(yaw,tilt),A);z=R[:,2];x=a-z/np.linalg.norm(z[:2])*back;x[2]=max(x[2],a[2]+.12)
                if r.end(h.q,x,R,.08):continue
                way,_=r.go(h.q,p,A,x,R,.08)
                if way is None:continue
                for q,Q in way['way']:h.follow(q,Q,'look under',tol=.02,rot=.12)
                v=self.shot('wrist','fire');S=see.Scene();S.add(v,h.q,'wrist');X,Cl,_=S.points();F=self.fire(X,Cl);self.rep.setdefault('peeks',[]).append(len(F))
                for q,Q in[*way['way'][-2::-1],(p,A)]:h.follow(q,Q,'back up',tol=.03,rot=.15)
                return self.judge(F,at)
        self.rep.setdefault('peeks',[]).append(None);return None,None
    def fresh(self,first=False):
        """Back to the first posture, a step away from the counter, and a new look. All routes begin there."""
        import vessel
        h=self.h;h.close=0.;vessel.go_back(h)
        if not first:h.drive(np.array([-.12,0.]),'step back')
        self.scene()
    def run(self,state,name,limit=5):
        h=self.h;r=self.rep;P,Cl,_=self.scene(self.v);fl=flames(P,Cl);r['flame']=None if len(fl)<12 else np.median(fl,0);r['flame_points']=len(fl);self.W=[];self.red=see.tow(h.s,np.vstack((fl,glow(P,Cl))))
        kind=None
        for x in sorted(self.rows0,key=lambda x:x['kind']=='top'):      # bars of a grate can look like knobs on top
            w=[np.array(w)for w in x['world']]
            if x['kind']=='top':w=self.front(w,lambda w:w)
            if len(w)>2:kind=x['kind'];self.W=w;r['rows_before']=len(w);break
        kind=self.row(P,kind)or kind
        if kind is None:return'no knobs seen'
        front=kind!='top';n=np.array([-1.,0,0])if front else np.array([0,0,1.]);done=set();known={};spun={};sense=1 if state=='off'else-1;tries=0;looked=0;miss={}
        here=lambda:[see.tob(h.s,w)for w in self.W]
        if name is None:name=r['burner']=nearest(here(),see.tob(h.s,self.want),kind)
        while tries<limit and looked<limit+6:
            score=prior(here(),name,kind,self.seen);left=[i for i in np.argsort(score)if i not in done];r['order']=[int(i)for i in left]
            if not left:break
            hot=[i for i in left if known.get(i,0.)>0 and(score[i]<score[left[0]]+.45 or all(j in known for j in left))]
            i=hot[0]if hot and state=='off'else next((i for i in left if i not in known),left[0]);c=here()[i];looked+=1
            b,notes=self.reach(c,n)
            if b is None:
                r.setdefault('blocked',[]).append((int(i),notes[-8:]))
                if miss.get(i,0)<2 and looked<limit+4:miss[i]=miss.get(i,0)+1;self.fresh(miss[i]>1);continue      # the likely knob gets another try from the first posture before others are touched
                done.add(i);continue
            _,off,W,a,room,_m=b;r.setdefault('stands',[]).append((int(i),off.round(3).tolist(),round(float(a),2),round(float(room),2),round(float(_m),2)))
            if np.linalg.norm(off)>.03:
                h.travel(off,'base to knob');P,_c,_u=self.scene();self.row(P,kind);sc=prior(here(),name,kind,self.seen);top=min((j for j in range(len(sc))if j not in done and j not in known),key=lambda j:sc[j],default=i)
                if i not in known and top!=i and sc[top]<sc[i]-.15 and looked<limit+2:continue       # the nearer view shows another order
                b,notes=self.reach(here()[i],n)      # the real place differs a little from the planned one
                if b is None:
                    r.setdefault('blocked',[]).append((int(i),notes[-8:]))
                    if miss.get(i,0)<2:miss[i]=miss.get(i,0)+1;self.fresh(miss[i]>1);continue
                    done.add(i);continue
                _,off,W,a,room,_m=b
                if np.linalg.norm(off)>.03:h.travel(off,'base again')
            e=self.move(W,'to panel')
            if e>.03:
                r.setdefault('blocked',[]).append((int(i),'stopped %.0f mm away'%(1000*e)))
                if miss.get(i,0)<2:miss[i]=miss.get(i,0)+1;self.fresh(miss[i]>1);continue
                done.add(i);self.park();continue
            f,ks=self.look(here(),n,None,'close%d'%looked)
            if f is None or not ks:done.add(i);r.setdefault('blind',[]).append(int(i));self.park();continue
            ref=reference(ks,not front);r['off_deg']=round(np.rad2deg(ref),1)
            for k in ks:
                at=here();j=int(np.argmin([np.linalg.norm(k['p']-x)for x in at]))
                if np.linalg.norm(k['p']-at[j])>.045:self.W.append(see.tow(h.s,k['p']));j=len(self.W)-1
                d=turned(k,ref);known[j]=0. if min(d,np.pi-d)<.21 or k['ratio']<1.35 else d;self.W[j]=see.tow(h.s,k['p']);k['row']=j
            if state=='off':
                sc=prior(here(),name,kind);lit=[k for k in ks if known[k['row']]>0 and k['row']not in done];rest=[j for j in range(len(self.W))if j not in known and j not in done]
                if rest and lit and min(sc[k['row']]for k in lit)>min(sc[j]for j in rest)+.45:lit=[]        # turned, but hardly the named one: look at the likely one first
                if not lit and rest and not(any(k['row']==i for k in ks)and layout(here(),name,kind)[i]>.6):self.park();continue                      # all closed here: look at the others first
                k=min(lit,key=lambda k:prior(here(),name,kind)[k['row']])if lit else next((k for k in ks if k['row']==i),None)
            else:k=next((k for k in ks if k['row']==i),None)
            if k is None:done.add(i);self.park();continue
            tries+=1;j=k['row'];d=known.pop(j)
            t=self.turn(k,f,sense,(d+.12 if d>.45 else d+np.pi+.15)if state=='off'else 1.05)
            if state=='on':
                for turn_ in range(3):
                    k2,f2=self.again(k,f)
                    if k2 is None:break
                    real=float((k2['ang']-k['ang']+np.pi/2)%np.pi-np.pi/2)if k2['ratio']>1.5 and k['ratio']>1.5 else t;real=real+np.pi if real<-.15 and t>1. else real;r.setdefault('real',[]).append((int(j),round(t,2),round(real,2)))
                    if abs(real)>.45 or turn_==2:t=abs(real);break
                    t=abs(real)+self.turn(k2,f2,sense if turn_==0 or abs(real)>.12 else-sense,1.05-abs(real)*(abs(real)>.12))          # it slipped, or this knob opens the other way
                if t>.40:
                    r['turned']=[see.tow(h.s,k['p']),t]
                    if self.want is None:return'turned on'
                    ok,where=self.lit(self.want);high=False                       # the hand is still beside the panel
                    if ok is None:self.park();high=True;ok,where=self.lit(self.want)
                    if ok is None:ok,where=self.peek(self.want)
                    r.setdefault('fire',[]).append((int(j),ok,None if where is None else np.round(where,2).tolist()))
                    if ok:self.park();return'turned on'
                    b=None if where is None else nearest(here(),see.tob(h.s,where),kind);self.seen.append((int(j),b));done.add(j);known[j]=0.
                    if not high and k2 is not None:self.turn(k2,f2,1,t+.12)      # another burner burns: off again, then the next likely knob
                    if len(done)>=limit:break
                    self.park();continue
                if t<.05:done.add(j)
            else:
                spun[j]=spun.get(j,0.)+t
                if d==0. and t>2.4 or t<.05 or spun[j]>3.3:done.add(j);known[j]=0.              # half a turn without an effect: this one was off
            self.park()
        return'tries used'
    def park(self):
        """Straight back from the panel, then up."""
        h=self.h;h.close=0.;p,R=h.pose();h.follow(np.r_[max(.30,p[0]-.10),p[1],p[2]],R,'back off',tol=.02,rot=.15);p,R=h.pose();h.follow(np.r_[p[:2],max(p[2],1.22)],R,'rise',tol=.02,rot=.15)
def run(text,v,send,grab,budget,judge=None):
    t=parse(text)
    if t is None:return dict(reason='unsupported instruction')
    s=Knob(text,v,send,grab,budget)
    try:s.rep['reason']=s.run(*t)
    except Done:s.rep['reason']='native end'
    except Stop as e:s.rep['reason']='stopped: '+str(e)
    s.rep['steps_used']=s.h.n;return s.rep
def rows_of(S,s,note):
    """Knob rows in a picture set, in the world frame, for later use when the arm or a vessel hides them. S is at robot state s."""
    S.rebase(s);g=[dict(kind=x['kind'],world=[see.tow(s,k['c'])for k in x['knobs']])for x in coarse(S.points()[0])if len(x['knobs'])>2];note['panel_rows']=[[x['kind'],np.round(x['world'],3).tolist()]for x in g];return g
def turn_on_near(at,v,grab,hand,start,text='',rows=(),spots=(),out=None):
    """The step 'turn the burner on' after a vessel was put down. at: world point of its foot. hand: the one Hand of the episode. start: robot state at the start."""
    s=Knob(text,v,None,grab,None,want=np.asarray(at,float),hand=hand,start=start,rows=rows,spots=spots)
    if out is not None:out[0][out[1]]=s.rep;s.rep.pop('log')      # kept also when the episode ends in the middle
    try:s.rep['reason']=s.run('on',None)
    except Stop as e:s.rep['reason']='stopped: '+str(e)
    s.rep.pop('log',None);s.rep['steps_used']=s.h.n;return s.rep
