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
    k=(P[:,0]>.12)&(P[:,0]<1.0)&(abs(P[:,1])<.72)&(P[:,2]>base_z-.015)&(P[:,2]<base_z+.075);p=P[k]
    nx=int(.90/C);H=np.full((nx,ny),np.nan);i=((p[:,0]-.12)/C).astype(int).clip(0,nx-1);j=((p[:,1]+.72)/C).astype(int).clip(0,ny-1);o=np.argsort(p[:,2]);H[i[o],j[o]]=p[o,2]
    it=[]
    for a,b,h,w,r,n in _blobs(H,_bg(H,(21,21),.4),1,.009,.055,.014,.062):
        x=.12+(a+.5)*C;y=-.72+(b+.5)*C;q=p[(abs(p[:,0]-x)<h/2+C)&(abs(p[:,1]-y)<w/2+C)];it.append(dict(c=np.array([x,y,np.quantile(q[:,2],.95)]),w=max(w,h),h=r,n=n))
    for al,ac in((1,0),(0,1)):
        g=_groups(it,al,ac,.022)
        if len(g)>1:out.append(dict(kind='top',row='y'if al==1 else'x',knobs=g))
    out.sort(key=lambda g:-sum(min(k['n'],40)for k in g['knobs']));return out
def flames(P,C_,z=.92):
    """Points with the colour of a lit burner, just above the stove."""
    r,g,b=C_.astype(float).T;k=(P[:,2]>z-.01)&(P[:,2]<z+.10)&(P[:,0]>.15)&(P[:,0]<1.2)&(abs(P[:,1])<.8)&(b>70)&(b>1.4*r)&(b>1.35*g)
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
def layout(kn,name,kind):
    """Chance of every row member to be the knob of the named burner. Usual order of the burner knobs from left to right; an oven below adds two knobs
    that are no burner knobs (timer, temperature), mostly in the middle, sometimes at one end behind a wider gap. One hidden member may be missing in a wide gap."""
    y=np.array([c[1]for c in kn]);o=np.argsort(-y);Y=-y[o];n=len(o);out=np.zeros(n)
    if n<3:return out
    g=np.diff(Y);med=np.median(g);rows=[(1.,list(range(n)),g)]
    for j in np.nonzero(g>1.6*med)[0]:rows.append((.45,list(range(j+1))+[None]+list(range(j+1,n)),np.r_[g[:j],g[j]/2,g[j]/2,g[j+1:]]))
    for w0,idx,gg in rows:
        N=len(idx);m=np.median(gg)
        for t in ORDER:
            if name not in t:continue
            M=len(t);i=t.index(name)
            if kind=='top'and M==N and idx[i]is not None:out[o[idx[i]]]+=w0
            if kind=='front'and M==N:
                if idx[i]is not None:out[o[idx[i]]]+=.04*w0
            if kind=='front'and M+2==N:
                for s in range(0,M+1):                        # the pair stands before burner knob s
                    if s in(1,M-1):continue
                    if s in(0,M):w=(.06 if s==0 else .13)*np.exp(3.*(gg[1 if s==0 else M-1]/m-1))
                    else:w=.8*({2:.65,3:.28,4:.07}[s]if M==6 else 1./(M-3))*np.exp(1.*((gg[s-1]+gg[s+1])/2/m-1))
                    k=idx[i if i<s else i+2]
                    if k is not None:out[o[k]]+=w0*w
    return out/out.sum()if out.sum()>0 else out
def prior(kn,name,kind):
    """Order of candidate knobs for a burner name, low is good. Layout first, plain left-right position when the row fits no usual layout."""
    y=np.array([c[1]for c in kn]);n=len(y);r=(y.max()-y)/max(1e-6,np.ptp(y));want=dict(left=0.,right=1.,center=.5).get(name.split()[-1],.5)
    if n>3 and' 'in name and want!=.5:want=want+(0. if name.startswith('front')else 1.)*(1. if want==0. else -1.)/(n-1)
    return .3*abs(r-want)+1.-layout(kn,name,kind)
def nearest(kn,at,kind):
    """Name of the burner under a thing at (x,y), seen from the row of knobs: columns by the middle of the row, front or rear by the distance behind the knobs."""
    x=float(np.median([c[0]for c in kn]));y=np.array([c[1]for c in kn]);u=(y.max()+y.min())/2-at[1];deep=at[0]-x>(.33 if kind=='front'else .24)
    side='center'if abs(u)<.09 else'left'if u<0 else'right';return('rear 'if deep else'front ')+side
class Knob:
    used=();insist=False;far=STAND;fronts=(.50,.56,.62);nearer=.02;force=False
    def __init__(self,text,v,send,grab,budget,want=None):
        self.log=[];self.h=Hand(v,send,budget,self.log);self.v=v;self.grab=grab;self.k=0;self.rep=dict(text=text,log=self.log,looks=[],turns=[]);self.want=want;self.base0=see.tow(self.h.s,np.zeros(3));self.ahead=see.tow(self.h.s,np.array([1.,0,0]))-self.base0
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
        for X in(self.fronts if front else(.42,.48,.54,.60,.66)):
            for Y in(-.30,-.22,-.14,0.,.14,.22,.30):
                off=np.array([p[0]-X,p[1]-Y])
                if (see.tow(self.h.s,np.r_[off,0.])-self.base0)@self.ahead>self.nearer:continue        # never nearer to the stove than at the start
                t=np.array([X,Y,p[2]]);best=None
                for a in np.arange(-180,180,45.)*np.pi/180:
                    R=B@Rot.from_euler('z',a).as_matrix();q,e,r,l=arm.solve(arm.START,t+n*self.far-[0,0,z0],R,n=90)
                    if e>.004 or r>.03 or l<.06:continue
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
        h=self.h;P=self.S.points()[0];z0=h.s['base'][2];B=self.B(n);p0,R0=h.pose();best=None;notes=[];tried=0
        for sc,off,(w,a0) in self.stand(c,n,None,None)[:9]:
            o3=np.r_[off,0.];t=c-o3;Q=P-o3;Rt=plan.Router(Q[np.linalg.norm(Q-t,axis=1)>.03],z0,h.q);end=t+n*self.far
            for a in sorted({round(a0+x,3)for x in(0,np.pi/2,-np.pi/2,np.pi)},key=lambda a:Rot.from_matrix(B@Rot.from_euler('z',a).as_matrix()@R0.T).magnitude()):
                R1=B@Rot.from_euler('z',a).as_matrix();bad=Rt.end(h.q,end,R1,.08,tol)
                if bad:notes.append((off.round(2).tolist(),a,bad));continue
                for k,W in enumerate(self.ways(p0,R0,end,R1,n)):
                    q,x,R,ok=h.q,p0,R0,True;tried+=1
                    for b,Rb in W:
                        q,why,f,l=Rt.leg(q,x,R,b,Rb,.08,tolerate=tol)
                        if q is None:ok=False;notes.append((off.round(2).tolist(),a,k,why,round(f,2)));break
                        x,R=b,Rb
                    if not ok:continue
                    q2,e,r,l=arm.solve(q,t+n*.02-[0,0,z0],R1,n=60)
                    if e>.004 or r>.03 or l<.05:continue
                    room=min(2*np.pi,self.arc(q2,t+n*.02,B,a,a+2*np.pi)[0]-self.arc(q2,t+n*.02,B,a,a-2*np.pi)[0]);v=min(room,3.6)-.4*abs(off).sum()-.05*len(W)
                    if best is None or v>best[0]:best=(v,off,W,a,room)
                    break
            if best is not None and(best[4]>3. or tried>60):break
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
        def roll():R=h.pose()[1];M=B.T@R;return a0+(np.arctan2(M[1,0],M[0,0])-a0+np.pi)%(2*np.pi)-np.pi
        now=roll();last=now
        while still<16:
            ref+=s*.055 if s*(ref-now)<.30 else 0.;ref=goal if s*(ref-goal)>0 else ref
            x,R=h.pose();RR=B@Rot.from_euler('z',ref).as_matrix();h.tick(np.clip(1.1*(p-x),-.02,.02),np.clip(1.1*Rot.from_matrix(RR@R.T).as_rotvec(),-.35,.35),'turn')
            r=roll();now=last+((r-last+np.pi)%(2*np.pi)-np.pi);last=now
            if h.gap()<.0025:h.note('turn',0,p,'lost');return now,'lost'
            if s*(now-best)>.012:best=now;still=0
            else:still+=1
            if s*(goal-now)<.04:return now,'reached'
        return now,'stopped'
    def crowded(self,p,n,R,o=.08):
        """Does something stand next to the knob (a pan) where the hand would be? From the close picture."""
        P=self.close_cloud;h=(P-p)@n;side=np.linalg.norm((P-p)-h[:,None]*n,axis=1);Q=P[(h>.012)&(side>.030)&(h<.16)];return int(sum(plan.touching(Q,p,R,o,.0,.0)))if len(Q)else 0
    def nudge(self,k,f,sense,amount,info):
        """Turn the knob with closed fingers against the flank of its bar near one end; the hand keeps its narrow side towards a pan. Returns the angle turned."""
        h=self.h;n=f['n'];u,v=f['u'],f['v'];B=self.B(n);c=k['p']+n*(k['tip']+.0118);x0,R0=h.pose();M=B.T@R0;now=np.arctan2(M[1,0],M[0,0]);z0=h.s['base'][2];best=None
        side=k['half']+.0125;along=min(.012,.34*k['length']);d2=lambda a:np.cos(a)*u+np.sin(a)*v
        def tip(a,lead=0.):t=-sense*np.array([-np.sin(a),np.cos(a)]);e=np.array([np.cos(a),np.sin(a)]);w=e*along-t*(side-lead);return c+w[0]*u+w[1]*v      # t: way the bar end moves (closing is clockwise)
        self.S.rebase(h.s);W=np.concatenate((self.close_cloud,self.S.points()[0]));e_=(W-k['p'])@n;W=plan.thin(W[(e_>.030)&(e_<.45)&(np.linalg.norm(W-k['p'],axis=1)<.60)],.012);opts=[]      # pans and everything else that stands above the panel
        for lean in((0.,.35,.6)if n[2]>.6 else(0.,)):          # the hand may lean back, away from what stands on the stove
            Z=Rot.from_rotvec(u*lean).as_matrix();Z=Z if(Z@-n)[0]>=(-n)[0]else Z.T
            for r in(0.,np.pi,-np.pi,np.pi/2,-np.pi/2):
                R=Z@B@Rot.from_euler('z',r).as_matrix()
                for a in(k['ang'],k['ang']+np.pi):
                    w=0;ok=True;s0=tip(a,-.006);q=h.q
                    for x in[s0-R[:,2]*.09,s0-R[:,2]*.03,*[tip(a-sense*s*amount)for s in np.linspace(0,1,7)]]:
                        q,e,rr,l=arm.solve(q,x-[0,0,z0],R,n=60);ok&=e<.004 and rr<.03 and l>.04
                        if not ok:break
                        w+=sum(plan.touching(W,x,R,.0,.004,.006))+plan.body(W,q,z0,.006)
                    if ok:opts.append((w+.5*abs(r-now)+.4*lean+(.3 if abs(abs(r)-np.pi/2)<.1 else 0.),lean,r,a,w))
        if not opts:info['nudge']='no pose';return 0.
        opts.sort(key=lambda o:o[0]);way=lambda o:(o[1],int(round((o[3]-k['ang'])/np.pi)));fresh=[o for o in opts if way(o)not in self.used and o[4]<=opts[0][4]+6]or opts;_,lean,r,a,w=fresh[0];self.used.append(way(fresh[0]));info['pose']=[lean,round(r,2),round(float(a),2),int(w),len(opts)]
        Z=Rot.from_rotvec(u*lean).as_matrix();Z=Z if(Z@-n)[0]>=(-n)[0]else Z.T;R=Z@B@Rot.from_euler('z',r).as_matrix();out=-R[:,2]
        h.close=1.;s0=tip(a,-.006);h.follow(s0+out*.09,R,'face bar',tol=.004,rot=.06);h.follow(s0+out*.025,R,'line up bar',tol=.003,rot=.05,cap=.014,slack=16);h.follow(s0,R,'beside bar',tol=.003,rot=.06,cap=.008,slack=12)
        info['beside_mm']=round(1000*float(np.linalg.norm(h.pose()[0]-s0)),1)
        if info['beside_mm']>9.:self.back(out,.09,'leave');h.close=0.;info['nudge']='blocked';return 0.
        def bar():
            """Bar direction that puts its flank at the finger where the finger is now, and how far out the finger stands."""
            w=h.pose()[0]-c;w=np.array([w@u,w@v]);d=max(1e-4,np.linalg.norm(w));return np.arctan2(w[1],w[0])-sense*np.arcsin(min(1.,side/d))
        zero=last=a;gone=0.;most=0.;still=0;ticks=0
        while still<30 and ticks<50+75*amount:
            ticks+=1;b=bar();gone+=-sense*((b-last+np.pi)%(2*np.pi)-np.pi);last=b
            if gone>most+.010:most=gone;still=0
            else:still+=1
            if gone>amount-.06:break
            x,Rn=h.pose();press=min(.045,.010+.004*ticks);g=tip(b-sense*.1,press);h.tick(np.clip(1.3*(g-x),-.05,.05),np.clip(1.1*Rot.from_matrix(R@Rn.T).as_rotvec(),-.35,.35),'push bar')      # always the same place on the bar, pressed square to it: the finger does not slide off its end
        info.update(nudge=round(most,2),bar_from=round(float(a),2));self.back(out,.09,'leave');h.close=0.;return float(max(0.,most))
    def turn(self,k,f,sense,amount):
        """Grasp across the bar and turn. sense +1 closes, -1 opens. Regrasps until amount is done. Returns the angle turned."""
        h=self.h;n=f['n'];total=0.;info=dict(at=k['p'],want=amount*sense,parts=[]);self.rep['turns'].append(info);z0=h.s['base'][2];x0,R0=h.pose();wide=min(.08,2*k['half']+.022);h.close=0.;pick=None
        self.S.rebase(h.s);W=np.concatenate((self.close_cloud,self.S.points()[0]));e_=(W-k['p'])@n;W=plan.thin(W[(e_>.028)&(e_<.45)&(np.linalg.norm(W-k['p'],axis=1)<.60)],.012)      # what stands above the panel
        # the pads close along the hand x axis, which must cross the bar. Bar angle in the panel (u,v) is ang; hand x at roll a points to (cos a,-sin a) there.
        base=-(k['ang']+np.pi/2)
        for lean in((0.,.3,.45,.6)if n[2]>.6 else(0.,)):              # next to a pan the hand leans back towards the robot and turns about its own axis
            low=np.sin(lean)*(wide/2+.014)+.0093*np.cos(lean)-k['tip']-.0093+.001
            if low>k['top']-k['tip']-.003:continue
            Z=Rot.from_rotvec(f['u']*lean).as_matrix();Z=Z if(Z@-n)[0]>=(-n)[0]else Z.T;B=Z@self.B(n);p=k['p']+n*(k['tip']+.0093+max(0.,low));M=B.T@R0;now=np.arctan2(M[1,0],M[0,0]);opts=[]
            for a in[base+j*np.pi for j in range(-3,4)]:
                if abs(a-now)>2.*np.pi:continue
                q=h.q
                e_,q=self.arc(q,x0,B,now,a)                     # the hand rolls in front of the panel first
                if abs(e_-a)>.02:continue
                q,e,r,l=arm.solve(q,p-[0,0,z0],B@Rot.from_euler('z',a).as_matrix(),n=60)
                if e>.004 or r>.03 or l<.05:continue
                end,_=self.arc(q,p,B,a,a+sense*amount);opts.append((min(sense*(end-a),amount)-.05*abs(a-now),a,sense*(end-a),q))
            if not opts:info['why']='no hand pose at the knob';continue
            _,a,reach,q=max(opts,key=lambda o:o[0]);arm_=2*plan.body(W,q,z0,.004)if n[2]>.6 else 0;full=[B@Rot.from_euler('z',a+sense*t*amount).as_matrix()for t in(0.,.25,.5,.75,1.)];crowd=[self.crowded(p,n,X,wide)+(sum(plan.touching(W,p,X,wide,.002,.004))if n[2]>.6 else 0)+arm_ for X in full]
            if lean==0.:info['crowd']=crowd
            if lean==0. and self.insist:pick=(0,lean,B,p,a,reach,crowd,now);info['insist']=True;break          # pushing did not help: grasp upright all the same, a pan gives way
            if pick is None or max(crowd)<pick[0]-6:pick=(max(crowd),lean,B,p,a,reach,crowd,now)
            if max(crowd)<=8:break
        if pick is None:return 0.
        info.pop('why',None);_,lean,B,p,a,reach,crowd,now=pick;out=-B[:,2];info.update(lean=lean,roll=a,reach=reach,crowd2=crowd)
        for o in(0,):
            R=B@Rot.from_euler('z',a).as_matrix()
            if max(crowd)>14 and not self.insist or self.force:return self.nudge(k,f,sense,amount,info)
            m=int(np.ceil(abs(a-now)/1.0))
            for t in(range(1,m)if m>2 else()):h.follow(x0,B@Rot.from_euler('z',now+(a-now)*t/m).as_matrix(),'roll',tol=.04,rot=.35)          # a long roll goes the planned way round, not the short one
            h.width=wide;h.follow(p+out*max(.07,self.far-.09),R,'face knob',tol=.004,rot=.05)
            ok=h.follow(p+out*.035,R,'line up',tol=.0025,rot=.04,cap=.012,slack=16)
            if ok or np.linalg.norm(h.pose()[0]-p-out*.035)<.004:h.follow(p,R,'enter',tol=.0025,rot=.04,cap=.007,slack=16)
            h.width=None;h.close=0.;info['enter_mm']=round(1000*float(np.linalg.norm(h.pose()[0]-p)),1)
            if info['enter_mm']>9.:self.back(out,.09,'leave');info['why']='blocked on the way in';return self.nudge(k,f,sense,amount,info)
            h.grip(1,14,'hold');info['gap_mm']=round(1000*h.gap(),1)
            if h.gap()<.0025:h.grip(0,8,'open');self.back(out,.09,'leave');info['why']='nothing between the fingers';return total
            end,why=self.twist(p,B,a,a+sense*min(amount,max(.3,reach)),h.q);total=sense*(end-a);info['parts'].append((round(total,2),why))
            h.grip(0,9,'open');self.back(out,.09,'leave')
        return total
    def row(self,P,kind=None):
        """Knob rows seen now, joined with what was known in the world frame."""
        g=[x for x in coarse(P)if kind is None or x['kind']==kind];new=[]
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
    def lit(self,at):
        """Fire within .17 m of a point: True, fire only elsewhere: False, no fire to be seen: None (electric or hidden)."""
        P,Cl,_=self.scene();f=flames(P,Cl)
        if len(f)<12:return None
        d=np.linalg.norm(f[:,:2]-see.tob(self.h.s,at)[:2],axis=1);return bool((d<.17).sum()>=8)
    def run(self,state,name,limit=5):
        h=self.h;r=self.rep;P,Cl,_=self.scene(self.v);fl=flames(P,Cl);r['flame']=None if len(fl)<12 else np.median(fl,0);r['flame_points']=len(fl);self.W=[]
        kind=self.row(P)
        if kind is None:return'no knobs seen'
        front=kind=='front';n=np.array([-1.,0,0])if front else np.array([0,0,1.]);done=set();half=set();known={};spun={};miss={};last={};sense=1 if state=='off'else-1;tries=0;looked=0;homed=False;home=h.pose()
        here=lambda:[see.tob(h.s,w)for w in self.W]
        if name is None:name=r['burner']=nearest(here(),see.tob(h.s,self.want),kind)
        while tries<limit and looked<limit+3:
            score=prior(here(),name,kind);left=[i for i in np.argsort(score)if i not in done];r['order']=[int(i)for i in left]
            if not left:break
            hot=[i for i in left if known.get(i,0.)>0 and(score[i]<score[left[0]]+.45 or all(j in known for j in left))]
            i=hot[0]if hot and state=='off'else next((i for i in left if i not in known),left[0]);c=here()[i];looked+=1
            b,notes=self.reach(c,n)
            if b is None:
                r.setdefault('blocked',[]).append((int(i),notes[-8:]))
                if i in known and not homed:homed=True;h.follow(*home,'home',tol=.02,rot=.15);self.scene();continue      # try again from the first posture
                done.add(i);continue
            _,off,W,a,room=b;r.setdefault('stands',[]).append((int(i),off.round(3).tolist(),round(float(a),2),round(float(room),2)))
            if np.linalg.norm(off)>.03:
                h.travel(off,'base to knob');P,_c,_u=self.scene();self.row(P,kind);sc=prior(here(),name,kind);top=min((j for j in range(len(sc))if j not in done and j not in known),key=lambda j:sc[j],default=i)
                if i not in known and top!=i and sc[top]<sc[i]-.15 and looked<limit+2:continue       # the nearer view shows another order
                b,notes=self.reach(here()[i],n)      # the real place differs a little from the planned one
                if b is None:r.setdefault('blocked',[]).append((int(i),notes[-8:]));done.add(i);continue
                _,off,W,a,room=b
                if np.linalg.norm(off)>.03:h.travel(off,'base again')
            e=self.move(W,'to panel')
            if e>.03:r.setdefault('blocked',[]).append((int(i),'stopped %.0f mm away'%(1000*e)));done.add(i);self.park();continue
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
            if state=='off'and k['row']in half and known[k['row']]==0.:done.add(k['row']);self.park();continue          # half a turn was done and it stands closed: this one was off
            tries+=1;j=k['row'];d=known.pop(j);miss[j]=miss.get(j,0)+1 if j in last and last[j]-d<.30 else 0;last[j]=d
            if miss[j]==0:self.used=[]                       # the last push did turn it: the same way again
            self.insist=miss[j]%2==1
            t=self.turn(k,f,sense,(d+.35 if d>.45 else d+np.pi+.45)if state=='off'else 1.05)
            if state=='on':
                if t>.55:
                    r['turned']=[see.tow(h.s,k['p']),t]
                    if self.want is None:return'turned on'
                    self.park();ok=self.lit(self.want);r.setdefault('fire',[]).append(ok)
                    if ok is not False:return'turned on'
                    done.add(j);known[j]=0.;continue                              # another burner burns: the next likely knob
                if t<.05:done.add(j)
            else:
                spun[j]=spun.get(j,0.)+t
                if d>.35 and miss[j]<4:known[j]=d;tries-=miss[j]<2;continue      # seen open and not closed yet: the same knob again, with another hand pose
                if d==0. and t>2.4 and j not in half:half.add(j);continue          # the bar can slip between the fingers: look at it once more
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
def turn_on_near(at,v,send,grab,budget,text=''):
    """For a composite step such as 'turn the burner on' after a kettle or pan was put down. at: world point of the thing on the burner."""
    s=Knob(text,v,send,grab,budget,want=np.asarray(at,float))
    try:s.rep['reason']=s.run('on',None)
    except Done:s.rep['reason']='native end'
    except Stop as e:s.rep['reason']='stopped: '+str(e)
    s.rep['steps_used']=s.h.n;return s.rep
